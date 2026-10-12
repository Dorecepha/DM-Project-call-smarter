package vn.edu.hcmiu.bankmining.eval;

import java.nio.file.Path;

import vn.edu.hcmiu.bankmining.model.ModelName;
import weka.core.Instances;

/**
 * Stretch goal (after 2026-11-01): show that a model trained on early calls degrades on later
 * calls. Rows of the raw file are in date order (May 2008 &ndash; Nov 2010) and the yes-rate
 * drifts from ~2&ndash;7% to ~50%, so the random split in {@code Preprocessor} hides this.
 */
public final class DriftExperiment {

    private DriftExperiment() {
    }

    /**
     * Chronological split: first {@code trainFraction} of rows (in file order) for training,
     * the rest for testing. Must run on the cleaned data BEFORE any shuffling.
     *
     * <p>TODO(Nhi): implement with {@code new Instances(data, 0, n)} /
     * {@code new Instances(data, n, data.numInstances() - n)}.
     */
    public static Instances[] chronologicalSplit(Instances cleaned, double trainFraction) {
        throw new UnsupportedOperationException("chronologicalSplit not implemented yet (Nhi)");
    }

    /**
     * Compare the random-split score with the chronological-split score for {@code model},
     * then try one fix (e.g. a sliding window of recent rows, or relying on the economic
     * indicators) and report all three.
     *
     * <p>TODO(Nhi): reuse {@code Evaluator} so the numbers are comparable; write
     * {@code outDir/drift.csv}.
     */
    public static void run(Instances cleaned, ModelName model, Path outDir) throws Exception {
        throw new UnsupportedOperationException("DriftExperiment not implemented yet (Nhi)");
    }
}
