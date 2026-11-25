package vn.edu.hcmiu.bankmining;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertTrue;

import java.nio.file.Files;
import java.nio.file.Path;
import java.util.List;
import java.util.Random;

import org.junit.jupiter.api.BeforeAll;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.io.TempDir;

import vn.edu.hcmiu.bankmining.data.DataLoader;
import vn.edu.hcmiu.bankmining.eval.EvalResult;
import vn.edu.hcmiu.bankmining.eval.Evaluator;
import vn.edu.hcmiu.bankmining.eval.HoldoutResult;
import vn.edu.hcmiu.bankmining.util.PathUtil;
import weka.classifiers.trees.J48;
import weka.core.Instances;

class EvaluatorTest {

    private static Instances smallTrain;
    private static Instances smallTest;

    @BeforeAll
    static void loadSmallStratifiedSubset() throws Exception {
        Path csv = PathUtil.requireFile("data/raw/bank-additional-full.csv");
        Instances raw = DataLoader.loadCsv(csv);
        raw.randomize(new Random(Config.SEED));
        raw.stratify(50);
        // Two disjoint ~824-row stratified slices keep unit tests fast.
        smallTrain = raw.testCV(50, 0);
        smallTest = raw.testCV(50, 1);
    }

    @Test
    void zeroRBaselineMatchesNoShareAndRandomRoc() throws Exception {
        List<EvalResult> results = Evaluator.baseline(smallTrain, smallTest);
        assertEquals(2, results.size());

        EvalResult cv = results.get(0);
        EvalResult test = results.get(1);

        assertEquals("ZeroR", cv.model);
        assertEquals("cv10", cv.setting);
        assertEquals(smallTrain.numInstances(), cv.rows);
        assertEquals(noSharePercent(smallTrain), cv.accuracy, 1e-6);
        assertEquals(0.5, cv.rocAuc, 0.02);

        assertEquals("ZeroR", test.model);
        assertEquals("test", test.setting);
        assertEquals(smallTest.numInstances(), test.rows);
        assertEquals(noSharePercent(smallTest), test.accuracy, 1e-6);
        assertEquals(0.5, test.rocAuc, 1e-6);
    }

    @Test
    void j48CrossValidateEvaluatesEveryTrainingRow() throws Exception {
        EvalResult cv = Evaluator.crossValidate("DECISIONTREE", new J48(), smallTrain, 10);

        assertEquals("DECISIONTREE", cv.model);
        assertEquals("cv10", cv.setting);
        assertEquals(smallTrain.numInstances(), cv.rows);
        assertTrue(cv.rocAuc > 0.5, "J48 ROC-AUC should beat random guessing");
        assertTrue(cv.buildMs >= 0.0 && cv.predictMs >= 0.0);
    }

    @Test
    void writeResultsWritesHeaderOnceAndAppendsRows(@TempDir Path tmpDir) throws Exception {
        List<EvalResult> results = Evaluator.baseline(smallTrain, smallTest);
        Evaluator.writeResults(tmpDir, results.get(0));
        Evaluator.writeResults(tmpDir, results.get(1));

        List<String> lines = Files.readAllLines(tmpDir.resolve(Evaluator.RESULTS_FILE));
        assertEquals(3, lines.size());
        assertEquals(EvalResult.CSV_HEADER, lines.get(0));
        assertEquals(results.get(0).toCsvRow(), lines.get(1));
        assertEquals(results.get(1).toCsvRow(), lines.get(2));
    }

    @Test
    void writeResultsReplacesRowsWithTheSameModelAndSetting(@TempDir Path tmpDir) throws Exception {
        List<EvalResult> results = Evaluator.baseline(smallTrain, smallTest);
        Evaluator.writeResults(tmpDir, results);
        Evaluator.writeResults(tmpDir, results);   // e.g. running evaluate twice

        List<String> lines = Files.readAllLines(tmpDir.resolve(Evaluator.RESULTS_FILE));
        assertEquals(3, lines.size(), "header + one row per (model, setting), no duplicates");
    }

    @Test
    void evaluateOnTestKeepsTrainedModelAndOneProbabilityPerTestRow() throws Exception {
        HoldoutResult h = Evaluator.evaluateOnTest("DECISIONTREE", new J48(), smallTrain, smallTest);

        assertEquals(smallTest.numInstances(), h.pYes.length);
        for (double p : h.pYes) {
            assertTrue(p >= 0.0 && p <= 1.0);
        }
        int yes = smallTest.classAttribute().indexOfValue(Config.POSITIVE_CLASS);
        assertEquals(h.model.distributionForInstance(smallTest.instance(0))[yes], h.pYes[0], 1e-12,
                "pYes must come from the returned (already trained) model");
    }

    private static double noSharePercent(Instances data) {
        int no = data.classAttribute().indexOfValue("no");
        int count = 0;
        for (int i = 0; i < data.numInstances(); i++) {
            if ((int) data.instance(i).classValue() == no) {
                count++;
            }
        }
        return 100.0 * count / data.numInstances();
    }
}
