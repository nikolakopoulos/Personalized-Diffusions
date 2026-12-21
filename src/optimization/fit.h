#ifndef PD_OPTIMIZATION_FIT_H
#define PD_OPTIMIZATION_FIT_H

#include <stddef.h>
#include <perdif/perdif.h>

// Check BLAS dimensions and workspace sizes before computing any walks.
perdif_status pd_validate_fit(size_t n_candidates, size_t steps,
                              perdif_strategy strategy, perdif_loss loss);

// Fit one user's step weights. walks[k * n_candidates + c] holds the
// probability of candidate c at step k, including step zero. Candidate 0
// is the target. Both dimensions must be in [2, INT_MAX]. The caller owns
// all buffers and provides space for steps = K + 1 weights in theta.
perdif_status pd_optimize(size_t n_candidates, size_t steps, const double *walks,
                          perdif_strategy strategy, perdif_loss loss, double *theta);

// Reuse the same dimensions, loss and strategy across a worker's users.
// A workspace is mutable. Do not share it between simultaneous fits.
typedef struct pd_fit_workspace pd_fit_workspace;
perdif_status pd_fit_create(pd_fit_workspace **out, size_t n_candidates, size_t steps,
                            perdif_strategy strategy, perdif_loss loss);
void pd_fit_free(pd_fit_workspace *w);

// Same input layout and output as pd_optimize. Does not retain either buffer.
perdif_status pd_fit_run(pd_fit_workspace *w, const double *walks, double *theta);
perdif_status pd_fit_run_ex(pd_fit_workspace *w, const double *walks, double *theta,
                             perdif_projection mode, perdif_diagnostics *diagnostics);

// Dictionary only. A failed certificate restarts the normal projected path.
perdif_status pd_fit_run_hull(pd_fit_workspace *w, const double *walks, double *theta,
                               perdif_projection mode, perdif_diagnostics *diagnostics,
                               perdif_solver_info *info);

#endif
