package vn.edu.hcmiu.bankmining;

/**
 * Project-wide constants. Change values here, never inline them elsewhere.
 */
public final class Config {

    /** The one random seed for splits, cross-validation and any randomised learner. */
    public static final int SEED = 1;

    /** Default fraction of rows that go to the test file in {@code preprocess}. */
    public static final double DEFAULT_TEST_RATIO = 0.2;

    /** Default directory for model files and results (relative to the working directory). */
    public static final String DEFAULT_OUTPUT_DIR = "output";

    /** Name of the class (target) attribute. Always look it up by name, never assume "last". */
    public static final String CLASS_ATTRIBUTE = "y";

    /** The class value we predict and rank by ("will subscribe"). Precision, recall, F1, ROC-AUC
     *  and PR-AUC are always reported for this value. */
    public static final String POSITIVE_CLASS = "yes";

    /** Field separator of the raw UCI CSV. */
    public static final String RAW_CSV_SEPARATOR = ";";

    /** File names written by {@code preprocess}. */
    public static final String TRAIN_FILE = "train.arff";
    public static final String TEST_FILE = "test.arff";

    private Config() {
    }
}
