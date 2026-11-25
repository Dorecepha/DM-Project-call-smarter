package vn.edu.hcmiu.bankmining.model;

import vn.edu.hcmiu.bankmining.Config;
import weka.classifiers.Classifier;
import weka.classifiers.meta.CostSensitiveClassifier;
import weka.classifiers.trees.J48;
import weka.classifiers.trees.RandomForest;
import weka.core.Instances;
import weka.core.Utils;

/**
 * Creates an untrained classifier for each {@link ModelName}.
 *
 * <p>Anything that LEARNS from the data before the classifier (imputation, normalisation,
 * discretisation, attribute selection, resampling) belongs here, wrapped in
 * {@code weka.classifiers.meta.FilteredClassifier}, so that it is re-learned inside every
 * cross-validation fold and never sees test rows. See the leakage rule in
 * {@code data/Preprocessor}.
 */
public final class ModelFactory {

    private ModelFactory() {
    }

    /**
     * Creates the untrained classifier for {@code name}.
     *
     * @param header the training data (only its header is used: the cost-sensitive model needs
     *               to know which class value is "yes")
     */
    public static Classifier create(ModelName name, Instances header) throws Exception {
        switch (name) {
            case DECISIONTREE:
                return decisionTree();
            case RANDOMFOREST:
                return randomForest();
            case COSTSENSITIVE:
                return costSensitive(header);
            default:
                throw new IllegalArgumentException("No factory entry for " + name);
        }
    }

    /**
     * Step 2 model: unpruned J48 with at least 50 rows per leaf ({@code -U -M 50}, decisions.md
     * #13). Pruning made the tree so small that many clients shared one probability, which hurt
     * the ranking; the large leaves already prevent tiny, overfitted leaves.
     */
    static Classifier decisionTree() {
        J48 tree = new J48();
        tree.setUnpruned(true);
        tree.setMinNumObj(50);
        return tree;
    }

    /**
     * Step 3 model: random forest of 100 trees with at least 100 rows per leaf ({@code -M 100},
     * decisions.md #14). The large leaves give each tree smoother probabilities than Weka's
     * default (1 row per leaf), which ranks clients better.
     */
    static Classifier randomForest() throws Exception {
        RandomForest forest = new RandomForest();
        forest.setOptions(Utils.splitOptions("-M 100"));
        forest.setSeed(Config.SEED);
        return forest;
    }

    /**
     * Step 3 cost-sensitive model: the random forest wrapped in a {@link CostSensitiveClassifier}
     * with the cost matrix of {@link CostConfig} (decisions.md #15, #16).
     */
    static Classifier costSensitive(Instances header) throws Exception {
        CostSensitiveClassifier c = new CostSensitiveClassifier();
        c.setClassifier(randomForest());
        c.setCostMatrix(CostConfig.costMatrix(header));
        c.setMinimizeExpectedCost(COST_BY_THRESHOLD);
        c.setSeed(Config.SEED);
        return c;
    }

    /** decisions.md #15: false = reweight the training rows, true = move the decision cut-off. */
    static final boolean COST_BY_THRESHOLD = false;
}
