package vn.edu.hcmiu.bankmining.data;

import java.nio.file.Path;
import java.util.ArrayList;
import java.util.Collections;
import java.util.HashSet;
import java.util.List;
import java.util.Random;
import java.util.Set;

import vn.edu.hcmiu.bankmining.Config;
import weka.core.Attribute;
import weka.core.Instance;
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
 * <p>Every rule below is listed in {@code docs/decisions.md}; all Step 1 rows (#1&ndash;#12) were
 * decided at the kick-off on 2026-10-18. Do not implement a rule whose Choice there is "OPEN".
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
     * <p>TODO(Nhi): implement the rules below and call them here in the order of decisions.md #11
     * (decided): remove duplicates FIRST, on the raw rows, while {@code duration} still tells
     * different calls apart (after dropping it, 1,784 rows look like duplicates instead of 12);
     * always before the split. Expected result: 41,176 rows x 20 attributes (docs/data-contract.md).
     */
    public static Instances applyCleaningRules(Instances data) throws Exception {
        Instances out = data;
        out = removeDuplicates(out);      // decisions.md #6 (decided; must run first, see #11)
        out = dropDuration(out);          // decisions.md #1 (decided: drop)
        // out = recodePdays(out);           // decisions.md #4 (decided: 999 -> missing)
        // treatUnknown: decisions.md #2, #3 (decided: keep "unknown" and `default` as is -> no code)
        // addContactedBeforeFlag: decisions.md #5 (decided: no flag, poutcome already is it -> no code)
        return out;
    }

    /**
     * TODO(Nhi): remove the {@code duration} attribute (decisions.md #1, already decided).
     * It is only known after the call, so it fails the leakage test. Hint:
     * {@code weka.filters.unsupervised.attribute.Remove} with {@code setAttributeIndices}, or
     * {@code Instances.deleteAttributeAt(data.attribute("duration").index())}.
     * The with-duration number for the leakage demo comes from the Weka Explorer on the raw
     * ARFF (docs/plan.md, task N3), so no with-duration option is needed here.
     */
    static Instances dropDuration(Instances data) throws Exception {
        Instances out = new Instances(data);
        Attribute durationAttr = out.attribute("duration");
        if (durationAttr != null) {
            out.deleteAttributeAt(durationAttr.index());
        }
        return out;
    }

    /**
     * Decided (decisions.md #2, #3): "unknown" stays its own category in every column and
     * {@code default} is kept unchanged, so this rule needs no code.
     *
     * <p>TODO(Nhi): delete this method and leave the comment in {@link #applyCleaningRules}
     * that cites #2/#3, so a reader sees the decision was made on purpose.
     */
    static Instances treatUnknown(Instances data) throws Exception {
        return data;
    }

    /**
     * TODO(Nhi): recode {@code pdays} (decisions.md #4, decided): every 999 becomes a missing
     * value {@code ?}; {@code pdays} stays numeric (0&ndash;27). 999 means "no day count recorded",
     * not a number of days. This only MARKS values as missing (a fixed per-row rule); filling
     * them in would be imputation, which learns from data and is not allowed here.
     * Hint: loop over the rows and call {@code Instance.setMissing(attrIndex)} where the value
     * is 999. Expected: 39,661 missing values after duplicates are removed.
     */
    static Instances recodePdays(Instances data) throws Exception {
        return data;
    }

    /**
     * Decided (decisions.md #5): no new flag. {@code poutcome = nonexistent} matches
     * {@code previous = 0} on every row, so {@code poutcome} already is the "contacted before"
     * flag; adding one would duplicate a column. This rule needs no code.
     *
     * <p>TODO(Nhi): delete this method and leave the comment in {@link #applyCleaningRules}
     * that cites #5.
     */
    static Instances addContactedBeforeFlag(Instances data) throws Exception {
        return data;
    }

    /**
     * TODO(Nhi): remove exact duplicate rows (decisions.md #6, decided) on the raw rows, before
     * dropping {@code duration} and before the split, so the same row cannot land in both train
     * and test. Hint: compare {@code Instance.toString()} in a {@code HashSet<String>}; keep the
     * first occurrence and print how many were removed (expected: 12).
     */
    static Instances removeDuplicates(Instances data) throws Exception {
        Instances out = new Instances(data, 0);
        Set<String> seen = new HashSet<>();
        int removed = 0;
        for (int i = 0; i < data.numInstances(); i++) {
            Instance row = data.instance(i);
            if (seen.add(row.toString())) {
                out.add(row);
            } else {
                removed++;
            }
        }
        System.out.println(removed + " duplicates removed");
        return out;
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
