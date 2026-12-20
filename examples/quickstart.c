// Learn a walk length from a held-out interaction, then rank two unseen items.
#include <perdif/perdif.h>
#include <stdio.h>
#include <stdlib.h>

int main(void) {
    // An outgoing CSR model for the cycle 0 -> 1 -> 2 -> 3 -> 0.
    const uint64_t offsets[] = {0, 1, 2, 3, 4};
    const uint64_t columns[] = {1, 2, 3, 0};
    const double weights[] = {1, 1, 1, 1};
    perdif_model *model = NULL;
    perdif_status status = perdif_model_create(&model, 4, 4, offsets, columns, weights);
    if (status != PERDIF_OK)
        goto done;

    // We have seen item 0. Item 1 is the validation target and item 3 a negative.
    const uint64_t played[] = {0, 1};
    const uint64_t candidates[] = {1, 3};
    const perdif_items history = {played, 1}, validation = {candidates, 2};
    enum { K = 2 };
    double theta[K + 1];
    status = perdif_fit(model, history, validation, K, PERDIF_SINGLE_BEST,
                        PERDIF_RMSE, theta, NULL);
    if (status != PERDIF_OK)
        goto done;

    // Add the validation interaction back before scoring the remaining items.
    const perdif_items updated = {played, 2};
    double scores[4];
    status = perdif_score(model, updated, K, theta, scores);
    if (status == PERDIF_OK) {
        printf("Weights for lengths 0, 1, 2: %.2f %.2f %.2f\n",
               theta[0], theta[1], theta[2]);
        printf("Unseen items: 2 (%.2f), 3 (%.2f)\n", scores[2], scores[3]);
    }

done:
    perdif_model_free(model);
    if (status != PERDIF_OK) {
        fprintf(stderr, "PerDif: %s\n", perdif_strerror(status));
        return EXIT_FAILURE;
    }
    return EXIT_SUCCESS;
}
