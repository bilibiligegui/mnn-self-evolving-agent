/* Trusted launcher for candidate C++ compile and test.

   A plain subprocess only separates processes. This helper additionally:
   - Landlock: candidate can read the compiler and C library, and write only
     the given work directory. Host files such as /etc/passwd are not readable.
   - Landlock network + seccomp: socket/connect and TCP bind/connect fail.
   - rlimits: CPU, address space, file size, open files, and no core dumps.
   - cleared environment: parent secrets are not inherited.
   --no-fork also denies fork/clone so a candidate binary cannot spawn helpers.
   The compiler path does not pass --no-fork, because g++ must vfork cc1plus.
*/
#define _GNU_SOURCE
#include <errno.h>
#include <fcntl.h>
#include <linux/filter.h>
#include <linux/landlock.h>
#include <linux/seccomp.h>
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/prctl.h>
#include <sys/resource.h>
#include <sys/stat.h>
#include <sys/syscall.h>
#include <unistd.h>

#ifndef landlock_create_ruleset
#define landlock_create_ruleset(attr, size, flags) syscall(444, (attr), (size), (flags))
#define landlock_add_rule(fd, type, attr, flags) syscall(445, (fd), (type), (attr), (flags))
#define landlock_restrict_self(fd, flags) syscall(446, (fd), (flags))
#endif

#define FS_HANDLED ( \
    LANDLOCK_ACCESS_FS_EXECUTE | LANDLOCK_ACCESS_FS_WRITE_FILE | \
    LANDLOCK_ACCESS_FS_READ_FILE | LANDLOCK_ACCESS_FS_READ_DIR | \
    LANDLOCK_ACCESS_FS_REMOVE_DIR | LANDLOCK_ACCESS_FS_REMOVE_FILE | \
    LANDLOCK_ACCESS_FS_MAKE_CHAR | LANDLOCK_ACCESS_FS_MAKE_DIR | \
    LANDLOCK_ACCESS_FS_MAKE_REG | LANDLOCK_ACCESS_FS_MAKE_SOCK | \
    LANDLOCK_ACCESS_FS_MAKE_FIFO | LANDLOCK_ACCESS_FS_MAKE_BLOCK | \
    LANDLOCK_ACCESS_FS_MAKE_SYM | LANDLOCK_ACCESS_FS_REFER | \
    LANDLOCK_ACCESS_FS_TRUNCATE)

#define RO_ACCESS (LANDLOCK_ACCESS_FS_EXECUTE | LANDLOCK_ACCESS_FS_READ_FILE | LANDLOCK_ACCESS_FS_READ_DIR)
#define RW_ACCESS (RO_ACCESS | LANDLOCK_ACCESS_FS_WRITE_FILE | LANDLOCK_ACCESS_FS_REMOVE_FILE | \
    LANDLOCK_ACCESS_FS_MAKE_REG | LANDLOCK_ACCESS_FS_MAKE_DIR | LANDLOCK_ACCESS_FS_REMOVE_DIR | \
    LANDLOCK_ACCESS_FS_TRUNCATE)
#define FILE_ONLY (LANDLOCK_ACCESS_FS_EXECUTE | LANDLOCK_ACCESS_FS_WRITE_FILE | \
    LANDLOCK_ACCESS_FS_READ_FILE | LANDLOCK_ACCESS_FS_TRUNCATE)

static void deny_nr(struct sock_filter *filter, int *n, int nr) {
    filter[(*n)++] = (struct sock_filter)BPF_JUMP(BPF_JMP | BPF_JEQ | BPF_K, nr, 0, 1);
    filter[(*n)++] = (struct sock_filter)BPF_STMT(BPF_RET | BPF_K, SECCOMP_RET_ERRNO | (EPERM & SECCOMP_RET_DATA));
}

static int install_seccomp(int no_fork) {
    struct sock_filter filter[80];
    int n = 0;
    int net[] = {
        __NR_socket, __NR_connect, __NR_accept, __NR_accept4, __NR_bind, __NR_listen,
        __NR_sendto, __NR_recvfrom, __NR_sendmsg, __NR_recvmsg, __NR_socketpair,
        __NR_sendmmsg, __NR_recvmmsg
    };
    filter[n++] = (struct sock_filter)BPF_STMT(BPF_LD | BPF_W | BPF_ABS, offsetof(struct seccomp_data, nr));
    for (unsigned i = 0; i < sizeof(net) / sizeof(net[0]); i++) deny_nr(filter, &n, net[i]);
    if (no_fork) {
        int spawn[] = {__NR_clone, __NR_clone3, __NR_fork, __NR_vfork, __NR_unshare, __NR_setns};
        for (unsigned i = 0; i < sizeof(spawn) / sizeof(spawn[0]); i++) deny_nr(filter, &n, spawn[i]);
    }
    filter[n++] = (struct sock_filter)BPF_STMT(BPF_RET | BPF_K, SECCOMP_RET_ALLOW);
    struct sock_fprog prog = {.len = (unsigned short)n, .filter = filter};
    if (prctl(PR_SET_NO_NEW_PRIVS, 1, 0, 0, 0) != 0) return -1;
    if (prctl(PR_SET_SECCOMP, SECCOMP_MODE_FILTER, &prog) != 0) return -1;
    return 0;
}

static int add_path(int ruleset, const char *path, uint64_t access) {
    int fd = open(path, O_PATH | O_CLOEXEC);
    if (fd < 0) {
        fprintf(stderr, "sandbox open %s: %s\n", path, strerror(errno));
        return -1;
    }
    struct stat st;
    if (fstat(fd, &st) != 0) {
        close(fd);
        return -1;
    }
    if (!S_ISDIR(st.st_mode)) access &= FILE_ONLY;
    struct landlock_path_beneath_attr attr = {.allowed_access = access, .parent_fd = fd};
    int rc = landlock_add_rule(ruleset, LANDLOCK_RULE_PATH_BENEATH, &attr, 0);
    int err = errno;
    close(fd);
    if (rc != 0) {
        fprintf(stderr, "sandbox rule %s: %s\n", path, strerror(err));
        errno = err;
        return -1;
    }
    return 0;
}

int main(int argc, char **argv) {
    unsigned long cpu = 20;
    unsigned long as_lim = (unsigned long)1 << 30;
    unsigned long fsize = 64UL << 20;
    unsigned long nofile = 256;
    const char *ro[48];
    const char *rw[16];
    int nro = 0;
    int nrw = 0;
    int no_fork = 0;
    int i = 1;
    for (; i < argc; i++) {
        if (strcmp(argv[i], "--") == 0) {
            i++;
            break;
        }
        if (i + 1 >= argc && strcmp(argv[i], "--no-fork") != 0) {
            fprintf(stderr, "missing value for %s\n", argv[i]);
            return 2;
        }
        if (strcmp(argv[i], "--cpu") == 0) cpu = strtoul(argv[++i], NULL, 10);
        else if (strcmp(argv[i], "--as") == 0) as_lim = strtoul(argv[++i], NULL, 10);
        else if (strcmp(argv[i], "--fsize") == 0) fsize = strtoul(argv[++i], NULL, 10);
        else if (strcmp(argv[i], "--nofile") == 0) nofile = strtoul(argv[++i], NULL, 10);
        else if (strcmp(argv[i], "--ro") == 0) {
            if (nro >= 48) return 2;
            ro[nro++] = argv[++i];
        } else if (strcmp(argv[i], "--rw") == 0) {
            if (nrw >= 16) return 2;
            rw[nrw++] = argv[++i];
        } else if (strcmp(argv[i], "--no-fork") == 0) no_fork = 1;
        else {
            fprintf(stderr, "bad arg %s\n", argv[i]);
            return 2;
        }
    }
    if (i >= argc) {
        fprintf(stderr, "missing command\n");
        return 2;
    }

    struct rlimit lim;
    lim.rlim_cur = lim.rlim_max = cpu;
    setrlimit(RLIMIT_CPU, &lim);
    lim.rlim_cur = lim.rlim_max = as_lim;
    setrlimit(RLIMIT_AS, &lim);
    lim.rlim_cur = lim.rlim_max = fsize;
    setrlimit(RLIMIT_FSIZE, &lim);
    lim.rlim_cur = lim.rlim_max = nofile;
    setrlimit(RLIMIT_NOFILE, &lim);
    lim.rlim_cur = lim.rlim_max = 0;
    setrlimit(RLIMIT_CORE, &lim);

    struct landlock_ruleset_attr ruleset = {
        .handled_access_fs = FS_HANDLED,
        .handled_access_net = LANDLOCK_ACCESS_NET_BIND_TCP | LANDLOCK_ACCESS_NET_CONNECT_TCP,
    };
    int rs = landlock_create_ruleset(&ruleset, sizeof(ruleset), 0);
    if (rs < 0) {
        perror("landlock_create_ruleset");
        return 3;
    }
    for (int k = 0; k < nro; k++) {
        if (add_path(rs, ro[k], RO_ACCESS) != 0) return 3;
    }
    for (int k = 0; k < nrw; k++) {
        if (add_path(rs, rw[k], RW_ACCESS) != 0) return 3;
    }
    if (prctl(PR_SET_NO_NEW_PRIVS, 1, 0, 0, 0) != 0) {
        perror("no_new_privs");
        return 3;
    }
    if (landlock_restrict_self(rs, 0) != 0) {
        perror("landlock_restrict_self");
        return 3;
    }
    close(rs);
    if (install_seccomp(no_fork) != 0) {
        perror("seccomp");
        return 3;
    }
    const char *tmpdir = nrw > 0 ? rw[0] : "/tmp";
    clearenv();
    setenv("PATH", "/usr/bin:/bin", 1);
    setenv("TMPDIR", tmpdir, 1);
    setenv("LANG", "C", 1);
    execvp(argv[i], &argv[i]);
    perror("exec");
    return 127;
}
