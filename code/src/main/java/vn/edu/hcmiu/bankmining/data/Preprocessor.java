package vn.edu.hcmiu.bankmining.data;

import java.nio.file.Path;
import java.util.ArrayList;
import java.util.Collections;
import java.util.HashSet;
import java.util.List;
import java.util.Random;
import java.util.Set;

import vn.edu.hcmiu.bankmining.Config;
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
     * The {@code preprocess --no-split} pipeline: raw CSV &rarr; the same cleaning rules &rarr; one
     * ARFF file with every remaining row in file order (no split, no shuffling). Use it to prepare a
     * new file for {@code predict}. Note that exact duplicate rows are still removed (#6), so the
     * output can have fewer rows than the CSV; the count is printed.
     */
    public static Instances runNoSplit(Path rawCsv, Path outFile) throws Exception {
        Instances clean = applyCleaningRules(DataLoader.loadCsv(rawCsv));
        DataLoader.saveArff(clean, outFile);
        return clean;
    }

    /** Output name for {@link #runNoSplit}: the CSV's name with {@code .arff}, e.g. {@code new-calls.arff}. */
    public static String noSplitFileName(Path rawCsv) {
        String name = rawCsv.getFileName().toString();
        int dot = name.lastIndexOf('.');
        return (dot > 0 ? name.substring(0, dot) : name) + ".arff";
    }

    /**
     * Applies the fixed, row-by-row cleaning rules in the order of decisions.md #11: duplicates
     * are removed FIRST, on the raw rows, while {@code duration} still tells different calls
     * apart (after dropping it, 1,784 rows would look like duplicates instead of 12). The split
     * comes after this method. Result on the UCI file: 41,176 rows x 20 attributes
     * (docs/data-contract.md).
     */
    public static Instances applyCleaningRules(Instances data) throws Exception {
        Instances out = data;
        out = removeDuplicates(out);      // decisions.md #6 (decided; must run first, see #11)
        out = dropDuration(out);          // decisions.md #1 (decided: drop)
        out = recodePdays(out);           // decisions.md #4 (decided: 999 -> missing)
        // treatUnknown: decisions.md #2, #3 (decided: keep "unknown" and `default` as is -> no code)
        // addContactedBeforeFlag: decisions.md #5 (decided: no flag, poutcome already is it -> no code)
        return out;
    }

    /**
     * Removes the {@code duration} attribute (decisions.md #1). It is only known after the call,
     * so it fails the leakage test. The with-duration numbers for the leakage demo come from the
     * Weka Explorer (decisions.md #1), so no with-duration option is needed here.
     *
     * @throws IllegalArgumentException if there is no {@code duration} attribute: the input is
     *         not the raw UCI schema, and silently skipping the rule could let the leak back in
     */
    static Instances dropDuration(Instances data) throws Exception {
        Instances out = new Instances(data);
        out.deleteAttributeAt(DataLoader.requireAttribute(out, "duration").index());
        return out;
    }

    /**
     * Recodes {@code pdays} (decisions.md #4): every 999 becomes a missing value {@code ?} and
     * {@code pdays} stays numeric (0&ndash;27). 999 means "no day count recorded", not a number
     * of days. This only MARKS values as missing (a fixed per-row rule); filling them in would be
     * imputation, which learns from the data and is not allowed here. Result on the UCI file:
     * 39,661 missing values.
     *
     * @throws IllegalArgumentException if there is no {@code pdays} attribute
     */
    static Instances recodePdays(Instances data) throws Exception {
        Instances out = new Instances(data);
        int pdaysIdx = DataLoader.requireAttribute(out, "pdays").index();
        for (int i = 0; i < out.numInstances(); i++) {
            Instance row = out.instance(i);
            if (!row.isMissing(pdaysIdx) && row.value(pdaysIdx) == 999.0) {
                row.setMissing(pdaysIdx);
            }
        }
        return out;
    }

    /**
     * Removes exact duplicate rows (decisions.md #6), keeping the first copy. Runs on the raw
     * rows, before {@code duration} is dropped and before the split, so the same row cannot land
     * in both train and test. Two rows are equal when their ARFF text ({@code Instance.toString()})
     * is equal. Prints how many rows were removed (12 on the UCI file).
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
