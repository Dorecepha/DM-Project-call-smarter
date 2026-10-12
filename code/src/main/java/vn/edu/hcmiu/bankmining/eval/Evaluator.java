package vn.edu.hcmiu.bankmining.eval;

import java.nio.file.Path;

import weka.classifiers.Classifier;
import weka.core.Instance;
import weka.core.Instances;

/**
 * Step 4: evaluation of one model.
 *
 * <p>Build time and prediction time are measured separately (assignment hint). The pattern:
 * <pre>
 * long t0 = System.nanoTime();
 * model.buildClassifier(train);
 * long buildNanos = System.nanoTime() - t0;
 *
 * t0 = System.nanoTime();
 * for (Instance x : test) model.distributionForInstance(x);
 * long predictNanos = System.nanoTime() - t0;
 * </pre>
 * {@link #timeBuild} and {@link #timePredict} implement exactly this.
 */
public final class Evaluator {

    private Evaluator() {
    }

    /** Trains {@code model} on {@code train}; returns the build time in nanoseconds. */
    public static long timeBuild(Classifier model, Instances train) throws Exception {
        long t0 = System.nanoTime();
        model.buildClassifier(train);
        return System.nanoTime() - t0;
    }

    /** Predicts every row of {@code data}; returns the total prediction time in nanoseconds. */
    public static long timePredict(Classifier model, Instances data) throws Exception {
        long t0 = System.nanoTime();
        for (Instance x : data) {
            model.distributionForInstance(x);
        }
        return System.nanoTime() - t0;
    }

    /**
     * 10-fold stratified cross-validation on the training file.
     *
     * <p>TODO(Nhu): {@code Evaluation eval = new Evaluation(train);
     * eval.crossValidateModel(model, train, 10, new Random(Config.SEED));} &mdash; note that
     * crossValidateModel copies the model per fold, so {@code model} itself stays untrained.
     * Return the Evaluation (or a small result object) for {@link #writeResults}.
     */
    public static Object crossValidate(Classifier model, Instances train, int folds) throws Exception {
        throw new UnsupportedOperationException("crossValidate not implemented yet (Nhu)");
    }

    /**
     * Train on the whole training file, evaluate on the separate test file.
     *
     * <p>TODO(Nhu): {@code eval.evaluateModel(model, test)}; use {@link #timeBuild} /
     * {@link #timePredict} for the timings. Report per-class precision/recall/F1 (the "yes"
     * class matters most: only ~11% of rows), {@code eval.areaUnderROC(yesIndex)}, and
     * {@code eval.toMatrixString()}.
     */
    public static Object evaluateOnTest(Classifier model, Instances train, Instances test) throws Exception {
        throw new UnsupportedOperationException("evaluateOnTest not implemented yet (Nhu)");
    }

    /**
     * Baseline every model must beat.
     *
     * <p>TODO(Nhu): same as above with {@code weka.classifiers.rules.ZeroR} (always predicts
     * "no", ~88.7% accuracy &mdash; which is why accuracy alone is a misleading metric here).
     */
    public static Object baseline(Instances train, Instances test) throws Exception {
        throw new UnsupportedOperationException("baseline not implemented yet (Nhu)");
    }

    /**
     * Appends one row per model to {@code outDir/results.csv}.
     *
     * <p>TODO(Nhu): agree the columns with the team (model, setting, accuracy, precision_yes,
     * recall_yes, f1_yes, roc_auc, build_ms, predict_ms, ...). The report tables are built
     * from this file, so keep the column set stable once agreed.
     */
    public static void writeResults(Path outDir, Object result) throws Exception {
        throw new UnsupportedOperationException("writeResults not implemented yet (Nhu)");
    }
}
