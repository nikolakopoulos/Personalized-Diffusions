// Original PerDif CLI by Dimitris Berberidis and Athanasios N. Nikolakopoulos.
#include <errno.h>
#include <getopt.h>
#include <limits.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

#include "cli.h"

static const struct {
    const char *name;
    perdif_strategy strategy;
} strategies[] = {
    {"single-best", PERDIF_SINGLE_BEST},
    {"free", PERDIF_FREE},
    {"ppr", PERDIF_PPR},
    {"hk", PERDIF_HK},
    {"dictionary", PERDIF_DICTIONARY},
};

static void usage(bool selection) {
    printf("Usage: %s [options]\n\n"
           "  -dataset=NAME     Use data/in/NAME and data/out/NAME (default yahoo)\n"
           "  -input_dir=PATH   Read dataset files directly from PATH\n"
           "  -output_dir=PATH  Write this run's results under PATH\n"
           "  -cache_dir=PATH   Reuse validated binary candidate lists under PATH\n"
           "  -cache_inputs     Also cache model and history CSR (requires -cache_dir)\n"
           "  -input_threads=N  Candidate loading budget (default 1, up to 4 useful)\n"
           "  -traversal=MODE   push (default), pull or auto (batch only)\n"
           "  -batch_width=N    1, 4, 8 (default), 16 or auto (batch only)\n"
           "  -push_kernel=MODE auto (default), portable or native for eight-lane push\n"
           "  -pull_kernel=MODE Independent eight-lane pull policy (same choices)\n"
           "  -profile          Report input wall times and summed worker times\n"
           "  -reference        Use the scalar reference implementation\n"
           "  -max_walk=K       Maximum number of steps (default 5)\n"
           "  -usr_threads=N    Number of workers across users (default CPU count)\n"
           "  -num_threads=N    Divide N workers across models and users instead\n"
           "  -help             Show this message\n",
           selection ? "perdif_mselect" : "perdif_learn");
    if (selection)
        printf("  -save_vals        Write validation scores at step %d (requires K >= %d)\n",
               VALIDATION_STEP, VALIDATION_STEP);
    else
        puts("  -strategy=NAME    single-best (default), free, dictionary, hk or ppr\n"
             "  -bpr_fit          Use pairwise fitting instead of squared rating error\n"
             "  -solver=NAME      projected (default) or hull, batch only\n"
             "                    Hull requires dictionary, hk or ppr\n"
             "  -projection=MODE  auto (default), baseline or reuse (batch only)\n"
             "                    With hull, applies only to projected fallback fits\n"
             "  -reuse_walks      Reuse training walks when test history adds only the\n"
             "                    validation target (batch only). With -profile, fit\n"
             "                    includes scoring and score is zero.\n"
             "  -reuse_tiles=N    Share walks across batches for up to N distinct\n"
             "                    validation targets per worker at a time (batch only).\n"
             "                    Set N >= 1 and omit -reuse_walks.\n"
             "  -diagnostics      Write per-user fit diagnostics (batch only)\n"
             "  -save_vals        Write test scores for each user and candidate");
}

static size_t positive_int(const char *option, const char *value) {
    char *end;
    errno = 0;
    long number = strtol(value, &end, 10);
    if (errno || *end || number < 1 || number >= INT_MAX)
        fail("%s must be a positive integer below %d", option, INT_MAX);
    return (size_t)number;
}

static perdif_kernel kernel(const char *value) {
    if (!strcmp(value, "auto"))
        return PERDIF_KERNEL_AUTO;
    if (!strcmp(value, "portable"))
        return PERDIF_KERNEL_PORTABLE;
    if (!strcmp(value, "native"))
        return PERDIF_KERNEL_NATIVE;
    fail("Unknown sparse kernel: %s", value);
}

static char *directory(const char *override, const char *base, const char *name) {
    if (!override)
        return join_path(base, name, "");
    if (!*override)
        fail("Expected a nonempty directory path");
    char *path = strdup(override);
    if (!path)
        fail("Cannot allocate directory path");
    return path;
}

options_t parse_options(int argc, char **argv, bool selection) {
    static const struct option options[] = {{"max_walk", required_argument, NULL, 'k'},
                                            {"usr_threads", required_argument, NULL, 'u'},
                                            {"num_threads", required_argument, NULL, 'n'},
                                            {"dataset", required_argument, NULL, 'd'},
                                            {"input_threads", required_argument, NULL, 'L'},
                                            {"input_dir", required_argument, NULL, 'I'},
                                            {"output_dir", required_argument, NULL, 'O'},
                                            {"cache_dir", required_argument, NULL, 'C'},
                                            {"cache_inputs", no_argument, NULL, 'c'},
                                            {"traversal", required_argument, NULL, 'T'},
                                            {"batch_width", required_argument, NULL, 'W'},
                                            {"push_kernel", required_argument, NULL, 'X'},
                                            {"pull_kernel", required_argument, NULL, 'Y'},
                                            {"profile", no_argument, NULL, 'P'},
                                            {"reference", no_argument, NULL, 'r'},
                                            {"strategy", required_argument, NULL, 's'},
                                            {"bpr_fit", no_argument, NULL, 'b'},
                                            {"solver", required_argument, NULL, 'S'},
                                            {"projection", required_argument, NULL, 'p'},
                                            {"reuse_walks", no_argument, NULL, 'R'},
                                            {"reuse_tiles", required_argument, NULL, 'A'},
                                            {"diagnostics", no_argument, NULL, 'D'},
                                            {"save_vals", no_argument, NULL, 'v'},
                                            {"target_metric", required_argument, NULL, 't'},
                                            {"itm_trsp", no_argument, NULL, 'i'},
                                            {"help", no_argument, NULL, 'h'},
                                            {NULL, 0, NULL, 0}};

    const char *name = "yahoo", *input = NULL, *output = NULL;
    long cpus = sysconf(_SC_NPROCESSORS_ONLN);
    options_t args = {.selection = selection,
                      .k = 5,
                      .batch_width = CHUNK,
                      .user_threads = cpus > 0 ? (size_t)cpus : 1,
                      .strategy = strategies[0].strategy,
                      .strategy_name = strategies[0].name,
                      .solver = PERDIF_SOLVER_PROJECTED,
                      .loss = PERDIF_RMSE};

    int opt;
    while ((opt = getopt_long_only(argc, argv, "h", options, NULL)) != -1) {
        if (selection && (opt == 'b' || opt == 's' || opt == 'S' || opt == 'p' ||
                          opt == 'D' || opt == 'R' || opt == 'A'))
            fail("Fitting options only apply to perdif_learn");
        switch (opt) {
        case 'k':
            args.k = positive_int("max_walk", optarg);
            break;
        case 'u':
            args.user_threads = positive_int("usr_threads", optarg);
            break;
        case 'n':
            args.total_threads = positive_int("num_threads", optarg);
            break;
        case 's': {
            size_t i = 0, count = sizeof(strategies) / sizeof(strategies[0]);
            while (i < count && strcmp(optarg, strategies[i].name))
                ++i;
            if (i == count)
                fail("Unknown strategy: %s", optarg);
            args.strategy = strategies[i].strategy;
            args.strategy_name = strategies[i].name;
            break;
        }
        case 'b':
            args.loss = PERDIF_PAIRWISE;
            break;
        case 'S':
            if (!strcmp(optarg, "projected"))
                args.solver = PERDIF_SOLVER_PROJECTED;
            else if (!strcmp(optarg, "hull"))
                args.solver = PERDIF_SOLVER_HULL;
            else
                fail("Unknown solver: %s", optarg);
            args.solver_name = optarg;
            break;
        case 'p':
            if (!strcmp(optarg, "auto"))
                args.projection = PERDIF_PROJECTION_AUTO;
            else if (!strcmp(optarg, "baseline"))
                args.projection = PERDIF_PROJECTION_BASELINE;
            else if (!strcmp(optarg, "reuse"))
                args.projection = PERDIF_PROJECTION_REUSE;
            else
                fail("Unknown projection mode: %s", optarg);
            args.projection_name = optarg;
            break;
        case 'D':
            args.diagnostics = true;
            break;
        case 'R':
            args.reuse_walks = true;
            break;
        case 'A':
            args.reuse_tiles = positive_int("reuse_tiles", optarg);
            break;
        case 'v':
            args.save_scores = true;
            break;
        case 'd':
            name = optarg;
            if (!*name || strchr(name, '/') || !strcmp(name, ".") || !strcmp(name, ".."))
                fail("Expected a dataset directory name, got '%s'", name);
            break;
        case 'L':
            args.input_threads = positive_int("input_threads", optarg);
            break;
        case 'I':
            input = optarg;
            break;
        case 'O':
            output = optarg;
            break;
        case 'C':
            if (!*optarg)
                fail("Expected a nonempty cache directory path");
            args.cache_dir = optarg;
            break;
        case 'c':
            args.cache_inputs = true;
            break;
        case 'T':
            if (!strcmp(optarg, "push"))
                args.traversal = PERDIF_TRAVERSAL_PUSH;
            else if (!strcmp(optarg, "pull"))
                args.traversal = PERDIF_TRAVERSAL_PULL;
            else if (!strcmp(optarg, "auto"))
                args.traversal = PERDIF_TRAVERSAL_AUTO;
            else
                fail("Unknown traversal mode: %s", optarg);
            args.traversal_name = optarg;
            break;
        case 'W':
            if (!strcmp(optarg, "auto"))
                args.batch_width = 0;
            else if (!strcmp(optarg, "1") || !strcmp(optarg, "4") ||
                     !strcmp(optarg, "8") || !strcmp(optarg, "16"))
                args.batch_width = positive_int("batch_width", optarg);
            else
                fail("Choose -batch_width=1, 4, 8, 16 or auto");
            args.width_name = optarg;
            break;
        case 'X':
            args.push_kernel = kernel(optarg);
            args.push_name = optarg;
            break;
        case 'Y':
            args.pull_kernel = kernel(optarg);
            args.pull_name = optarg;
            break;
        case 'P':
            args.profile = true;
            break;
        case 'r':
            args.reference = true;
            break;
        case 't':
        case 'i':
            // Older releases parsed these two flags but never used them.
            fprintf(stderr, "Ignoring legacy option -%s\n",
                    opt == 't' ? "target_metric" : "itm_trsp");
            break;
        case 'h':
            usage(selection);
            exit(EXIT_SUCCESS);
        default:
            exit(EXIT_FAILURE);
        }
    }
    if (optind < argc)
        fail("Unexpected argument: %s", argv[optind]);
    if (selection && args.save_scores && args.k < VALIDATION_STEP)
        fail("-save_vals requires -max_walk >= %d", VALIDATION_STEP);
    if (args.cache_inputs && !args.cache_dir)
        fail("-cache_inputs requires -cache_dir");
    if (args.reference && (args.width_name || args.push_name || args.pull_name))
        fail("Batch widths and sparse kernel options are incompatible with -reference");
    if (args.reference && args.traversal_name)
        fail("-traversal is incompatible with -reference");
    if (args.reuse_tiles) {
        if (args.reuse_walks)
            fail("Choose either -reuse_tiles=N or -reuse_walks");
        args.reuse_walks = true;
    }
    if (args.reference && args.reuse_walks)
        fail("%s is incompatible with -reference",
             args.reuse_tiles ? "-reuse_tiles" : "-reuse_walks");
    if (args.reference && (args.solver_name || args.projection_name || args.diagnostics))
        fail("-solver, -projection and -diagnostics are incompatible with -reference");
    if (args.solver == PERDIF_SOLVER_HULL && args.strategy != PERDIF_DICTIONARY &&
        args.strategy != PERDIF_PPR && args.strategy != PERDIF_HK)
        fail("-solver=hull requires -strategy=dictionary, hk or ppr");
    if (!args.projection_name) {
        args.projection = args.reference ? PERDIF_PROJECTION_BASELINE : PERDIF_PROJECTION_AUTO;
        args.projection_name = args.reference ? "baseline" : "auto";
    }

    args.input_dir = directory(input, "data/in", name);
    args.output_dir = directory(output, "data/out", name);
    if (!input && !selection)
        args.legacy_test = join_path("data/out", name, "/TestSet.csr");
    return args;
}
