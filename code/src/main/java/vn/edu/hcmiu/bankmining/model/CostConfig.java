package vn.edu.hcmiu.bankmining.model;

import vn.edu.hcmiu.bankmining.data.DataLoader;
import weka.classifiers.CostMatrix;
import weka.core.Instances;

/**
 * The one place for the cost assumptions (decisions.md #16). Used by the cost-sensitive model in
 * {@link ModelFactory} and by {@code eval/BusinessEval}.
 *
 * <p>Moro, Cortez &amp; Rita (2014) give no money figures: deposits differ in amount, rate and
 * term, so they judge models by AUC and by the share of subscribers reached when only part of
 * the clients is called. They also say a missed subscriber matters more to this bank than a
 * wasted call. We follow that: costs are in units of <b>one wasted call</b>, and a missed
 * subscriber costs {@link #MISSED_SUBSCRIBER} of them (an assumption, reported as a sweep over
 * {@link #RATIO_SWEEP}).
 */
public final class CostConfig {

    /** Cost of calling a client who does not subscribe (false positive): the unit. */
    public static final double WASTED_CALL = 1.0;

    /** Cost of not calling a client who would subscribe (false negative), in wasted calls. */
    public static final double MISSED_SUBSCRIBER = 5.0;

    /** Ratios (missed subscriber : wasted call) reported to show how much the result depends on #16. */
    public static final double[] RATIO_SWEEP = {1, 2, 5, 10};

    /** Contact budget of the paper's scenario: call only the best-ranked half of the clients. */
    public static final double CONTACT_BUDGET = 0.5;

    private CostConfig() {
    }

    /** Cost matrix with the default {@link #MISSED_SUBSCRIBER} cost. */
    public static CostMatrix costMatrix(Instances header) {
        return costMatrix(header, MISSED_SUBSCRIBER);
    }

    /**
     * Weka cost matrix (rows = actual class, columns = predicted class) for {@code header}'s class
     * attribute: actual "yes" predicted "no" costs {@code missedSubscriber}, actual "no" predicted
     * "yes" costs {@link #WASTED_CALL}, correct predictions cost 0. Class values are looked up by
     * name, so the matrix is right whatever order "no"/"yes" have in the file.
     */
    public static CostMatrix costMatrix(Instances header, double missedSubscriber) {
        if (header.numClasses() != 2) {
            throw new IllegalArgumentException("Expected a two-class problem, got " + header.numClasses());
        }
        int yes = DataLoader.positiveClassIndex(header);
        int no = 1 - yes;
        CostMatrix m = new CostMatrix(2);
        m.setCell(yes, no, missedSubscriber);
        m.setCell(no, yes, WASTED_CALL);
        return m;
    }

    /** Average cost per client of a confusion matrix ({@code m[actual][predicted]}). */
    public static double costPerClient(double[][] m, int yes, double missedSubscriber) {
        int no = 1 - yes;
        double n = m[0][0] + m[0][1] + m[1][0] + m[1][1];
        return (WASTED_CALL * m[no][yes] + missedSubscriber * m[yes][no]) / n;
    }
}
