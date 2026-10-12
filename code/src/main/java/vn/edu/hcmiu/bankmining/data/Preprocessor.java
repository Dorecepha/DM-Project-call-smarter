package vn.edu.hcmiu.bankmining.data;

import java.nio.file.Path;
import java.util.ArrayList;
import java.util.Collections;
import java.util.List;
import java.util.Random;

import vn.edu.hcmiu.bankmining.Config;
import weka.core.Instances;

/**
 * Step 1 pipeline: raw CSV &rarr; cleaning rules &rarr; stratified train/test split &rarr;
 * {@code train.arff} + {@code test.arff}.
 *
 * <h2>Leakage rule &mdash; what may happen here and what may not</h2>
 * <pre>
 * Preprocessor.java (before the split)        FilteredClassifier (inside each CV fold)
 * fixed rules that treat each row alone       anything that LEARNS from the data
 *   - drop duration                             - impute with mode / mean
 *   - recode pdays / derive flags               - normalise / discretise
 *   - remove duplicates                         - attribute selection
 *   - merge or rename categories                - rebalancing (resampling, SMOTE)
 * </pre>
 * Anything that computes a statistic over many rows (a mean, a mode, a selected subset of
 * attributes, a resampled class balance) must NOT be done here: it would see the test rows
 * and leak them into training. Put it in a {@code FilteredClassifier} in
 * {@code model/ModelFactory} so it is re-learned inside every cross-validation fold.
 *
 * <p>Leakage test for any column: <i>"At the moment the bank decides whether to call (right
 * before each call), would it know this value?"</i> If not, the column must not be an input.
 *
 * <p>Every rule below is listed in {@code docs/decisions.md}. Do not implement a rule whose
 * Choice there is still "OPEN".
 */
public final class Preprocessor {

    private Preprocessor() {
    }

    /** Result of {@link #split}. */
    public static final class Split {
        public final Instances train;
        public final Instances test;

        Split(Instances train, Instances test) {
            this.train = train;
            this.test = test;
        }
    }

    /** Full pipeline used by the {@code preprocess} command. */
    public static Split run(Path rawCsv, Path outDir, double testRatio, long seed) throws Exception {
        Instances raw = DataLoader.loadCsv(rawCsv);
        Instances clean = applyCleaningRules(raw);
        Split split = split(clean, testRatio, seed);
        DataLoader.saveArff(split.train, outDir.resolve(Config.TRAIN_FILE));
        DataLoader.saveArff(split.test, outDir.resolve(Config.TEST_FILE));
        return split;
    }

    /**
     * Applies the fixed, row-by-row cleaning rules. Currently returns the data unchanged.
     *
     * <p>TODO(Nhi): implement the rules below once their row in docs/decisions.md is decided,
     * then call them here in a deliberate order (removing duplicates should come after any
     * rule that changes column values, and always before the split).
     */
    public static Instances applyCleaningRules(Instances data) throws Exception {
        Instances out = data;
        // out = dropDuration(out);          // decisions.md #1 (decided: drop)
        // out = treatUnknown(out);          // decisions.md #2, #3
        // out = recodePdays(out);           // decisions.md #4
        // out = addContactedBeforeFlag(out); // decisions.md #5
        // out = removeDuplicates(out);      // decisions.md #6
        return out;
    }

    /**
     * TODO(Nhi): remove the {@code duration} attribute (decisions.md #1, already decided).
     * It is only known after the call, so it fails the leakage test. Hint:
     * {@code weka.filters.unsupervised.attribute.Remove} with {@code setAttributeIndices}, or
     * {@code Instances.deleteAttributeAt(data.attribute("duration").index())}.
     * Keep a way to produce a with-duration version for the leakage demo in the report.
     */
    static Instances dropDuration(Instances data) throws Exception {
        return data;
    }

    /**
     * TODO(Nhi): decide (decisions.md #2, #3) whether "unknown" stays a category, is merged,
     * or rows are deleted; and whether {@code default} is kept. Imputing with a mode/mean is
     * NOT allowed here (it learns from data) &mdash; that would go in a FilteredClassifier.
     * Hints: {@code weka.filters.unsupervised.attribute.MergeManyValues}, {@code RenameNominalValues}.
     */
    static Instances treatUnknown(Instances data) throws Exception {
        return data;
    }

    /**
     * TODO(Nhi): recode {@code pdays} (decisions.md #4). 999 is a code meaning "not previously
     * contacted", not a number of days. Options: binning to a nominal attribute, a separate
     * flag + missing value, etc. Hints: {@code weka.filters.unsupervised.attribute.NumericToNominal},
     * {@code Discretize} with fixed (not learned) cut points, or build a new {@code Attribute}.
     */
    static Instances recodePdays(Instances data) throws Exception {
        return data;
    }

    /**
     * TODO(Nhi): derive a "contacted before" flag (decisions.md #5). Decide whether it comes
     * from {@code previous > 0} or {@code pdays != 999}: they disagree on 4,110 rows.
     * Hints: {@code weka.filters.unsupervised.attribute.AddExpression} or
     * {@code Instances.insertAttributeAt} + {@code Instance.setValue}.
     */
    static Instances addContactedBeforeFlag(Instances data) throws Exception {
        return data;
    }

    /**
     * TODO(Nhi): remove exact duplicate rows (decisions.md #6) before the split, so the same
     * row cannot land in both train and test. Hint: compare {@code Instance.toString()} in a
     * {@code HashSet<String>}; keep the first occurrence and print how many were removed.
     */
    static Instances removeDuplicates(Instances data) throws Exception {
        return data;
    }

    /**
     * Stratified random split: each class is shuffled with {@code seed} and
     * {@code round(n_class * testRatio)} rows of it go to the test set. Both outputs keep the
     * original row order (rows are date-ordered; see decisions.md #8) and share one header.
     */
    public static Split split(Instances data, double testRatio, long seed) {
        if (!(testRatio > 0 && testRatio < 1)) {
            throw new IllegalArgumentException("test ratio must be between 0 and 1, got " + testRatio);
        }
        if (data.classIndex() < 0) {
            DataLoader.setClass(data);
        }
        Random rnd = new Random(seed);
        int numClasses = data.numClasses();
        List<List<Integer>> byClass = new ArrayList<>();
        for (int c = 0; c < numClasses; c++) {
            byClass.add(new ArrayList<>());
        }
        for (int i = 0; i < data.numInstances(); i++) {
            if (data.instance(i).classIsMissing()) {
                throw new IllegalArgumentException("Row " + (i + 1) + " has a missing class value");
            }
            byClass.get((int) data.instance(i).classValue()).add(i);
        }

        boolean[] isTest = new boolean[data.numInstances()];
        for (List<Integer> rows : byClass) {
            Collections.shuffle(rows, rnd);
            int nTest = (int) Math.round(rows.size() * testRatio);
            for (int k = 0; k < nTest; k++) {
                isTest[rows.get(k)] = true;
            }
        }

        Instances train = new Instances(data, 0);
        Instances test = new Instances(data, 0);
        for (int i = 0; i < data.numInstances(); i++) {
            (isTest[i] ? test : train).add(data.instance(i));
        }
        train.setRelationName(data.relationName() + "-train");
        test.setRelationName(data.relationName() + "-test");
        return new Split(train, test);
    }
}
