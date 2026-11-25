package vn.edu.hcmiu.bankmining.eval;

import weka.classifiers.Classifier;

/**
 * Result of {@link Evaluator#evaluateOnTest}: the metrics row for {@code results.csv}, plus the
 * model trained on the whole training file and its predicted probability of "yes" for every test
 * row. {@link BusinessEval} (lift, profit, call list) uses {@link #model} and {@link #pYes}, so it
 * works on the same fit as the reported metrics and never has to train the model again.
 */
public final class HoldoutResult {

    /** Metrics of the hold-out evaluation ({@code setting = test}). */
    public final EvalResult result;

    /** The model trained on the whole training file. */
    public final Classifier model;

    /** {@code pYes[i]} = predicted probability of "yes" for test row {@code i} (file order). */
    public final double[] pYes;

    HoldoutResult(EvalResult result, Classifier model, double[] pYes) {
        this.result = result;
        this.model = model;
        this.pYes = pYes;
    }
}
