package vn.edu.hcmiu.bankmining.eval;

import java.nio.file.Path;

import weka.classifiers.Classifier;
import weka.core.Instances;

/**
 * Business view of a model: "if we call only the top k% of clients ranked by predicted
 * probability of 'yes', how many subscribers do we reach and what does it cost?"
 *
 * <p>All cost numbers (cost of a call, value of a subscription) must come from ONE place that
 * the cost-sensitive model in {@code model/ModelFactory} also uses. The numbers themselves are
 * a team decision (record it in docs/decisions.md).
 */
public final class BusinessEval {

    private BusinessEval() {
    }

    /**
     * Lift / cumulative-gain curve.
     *
     * <p>TODO(Nhu): for each test row take {@code model.distributionForInstance(x)[yesIndex]},
     * sort descending, then for k = 5%, 10%, ..., 100% report the share of all "yes" rows that
     * fall in the top k% and the lift (that share divided by k). Write it to
     * {@code outDir/lift_<MODEL>.csv} so eda/ can plot it for the report.
     */
    public static void liftCurve(Classifier model, Instances test, Path outDir) throws Exception {
        throw new UnsupportedOperationException("liftCurve not implemented yet (Nhu)");
    }

    /**
     * Profit curve under the shared cost assumptions.
     *
     * <p>TODO(Nhu): profit(k) = value * (yes found in top k%) - callCost * (calls in top k%).
     * Report the k that maximises profit. Cost numbers: decided by the team, read from one place.
     */
    public static void profitCurve(Classifier model, Instances test, Path outDir) throws Exception {
        throw new UnsupportedOperationException("profitCurve not implemented yet (Nhu)");
    }

    /**
     * Ranked call list: the test rows ordered by predicted probability of "yes".
     *
     * <p>TODO(Nhu): write {@code outDir/call_list_<MODEL>.csv} with columns
     * rank, row (1-based index in the test file), p_yes, actual y.
     */
    public static void callList(Classifier model, Instances test, Path outDir) throws Exception {
        throw new UnsupportedOperationException("callList not implemented yet (Nhu)");
    }
}
