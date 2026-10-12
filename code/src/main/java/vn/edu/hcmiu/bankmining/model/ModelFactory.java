package vn.edu.hcmiu.bankmining.model;

import weka.classifiers.Classifier;
import weka.classifiers.trees.J48;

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

    public static Classifier create(ModelName name) throws Exception {
        switch (name) {
            case DECISIONTREE:
                return decisionTree();
            case STEP3_MODEL:
                // TODO(Tin): Step 3 second classifier (e.g. weka.classifiers.trees.RandomForest,
                //  weka.classifiers.functions.Logistic, weka.classifiers.bayes.NaiveBayes).
                throw new UnsupportedOperationException("STEP3_MODEL not implemented yet (Tin)");
            case COSTSENSITIVE:
                // TODO(Tin): weka.classifiers.meta.CostSensitiveClassifier wrapping the best base
                //  model, with a weka.classifiers.CostMatrix read from the shared cost config that
                //  BusinessEval also uses (one place for cost numbers).
                throw new UnsupportedOperationException("COSTSENSITIVE not implemented yet (Tin)");
            default:
                throw new IllegalArgumentException("No factory entry for " + name);
        }
    }

    /**
     * Step 2 model. Currently plain J48 with Weka defaults (-C 0.25 -M 2).
     *
     * <p>TODO(Nhu): choose and justify J48 options (confidence factor {@code setConfidenceFactor},
     * min leaf size {@code setMinNumObj}, {@code setUnpruned}), e.g. by comparing a few values
     * with 10-fold CV on the training file only. If any learned preprocessing is needed, wrap
     * the tree here: {@code FilteredClassifier fc = new FilteredClassifier();
     * fc.setFilter(...); fc.setClassifier(tree);}.
     */
    static Classifier decisionTree() {
        return new J48();
    }
}
