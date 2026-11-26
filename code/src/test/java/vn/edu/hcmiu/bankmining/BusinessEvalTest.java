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
import vn.edu.hcmiu.bankmining.eval.BusinessEval;
import vn.edu.hcmiu.bankmining.eval.DriftExperiment;
import vn.edu.hcmiu.bankmining.model.CostConfig;
import vn.edu.hcmiu.bankmining.util.PathUtil;
import weka.core.Instances;

class BusinessEvalTest {

    private static Instances raw;
    private static Instances small;

    @BeforeAll
    static void load() throws Exception {
        raw = DataLoader.loadCsv(PathUtil.requireFile("data/raw/bank-additional-full.csv"));
        small = new Instances(raw);
        small.randomize(new Random(Config.SEED));
        small.stratify(20);
        small = small.testCV(20, 0);   // ~2,060 rows, ~11% yes
        small.randomize(new Random(Config.SEED));   // stratify() groups rows by class; undo that order
    }

    /** p = 1 for every real subscriber and 0 for everyone else: the best possible ranking. */
    private static double[] perfect(Instances d) {
        int yes = DataLoader.positiveClassIndex(d);
        double[] p = new double[d.numInstances()];
        for (int i = 0; i < p.length; i++) {
            p[i] = (int) d.instance(i).classValue() == yes ? 1.0 : 0.0;
        }
        return p;
    }

    @Test
    void perfectRankingReachesEverySubscriberFirst(@TempDir Path dir) throws Exception {
        BusinessEval.Summary s = BusinessEval.run("PERFECT", perfect(small), small, dir);

        double yesShare = (double) s.subscribers / s.clients;          // ~0.11
        assertEquals(Math.min(1.0, 0.10 / yesShare), s.reachedAt10, 0.01);
        assertEquals(1.0, s.reachedAt50, 1e-12);
        assertEquals(1 - yesShare / 2, s.alift, 0.01, "area under a perfect gain curve");

        // With costs, the cheapest plan is to call exactly the subscribers: cost 0.
        for (int k = 0; k < CostConfig.RATIO_SWEEP.length; k++) {
            assertEquals(yesShare, s.bestShare[k], 1e-9);
            assertEquals(0.0, s.bestCost[k], 1e-12);
        }
    }

    @Test
    void uninformativeRankingIsNoBetterThanCallingAtRandom(@TempDir Path dir) throws Exception {
        double[] same = new double[small.numInstances()];        // all ties -> file order, i.e. random
        BusinessEval.Summary s = BusinessEval.run("NOINFO", same, small, dir);

        assertEquals(0.5, s.alift, 0.05);
        assertEquals(0.5, s.reachedAt50, 0.06);
        assertEquals(1.0, s.liftAt10, 0.35);
    }

    @Test
    void tiedProbabilitiesCountAtTheirExpectedValue(@TempDir Path dir) throws Exception {
        // One big tie: whatever the file order, every share must be the random-order value.
        double[] same = new double[small.numInstances()];
        BusinessEval.Summary s = BusinessEval.run("TIES", same, small, dir);
        assertEquals(0.5, s.reachedAt50, 0.001);
        assertEquals(0.1, s.reachedAt10, 0.001);
        assertEquals(1.0, s.liftAt10, 0.01);
        assertEquals(0.5, s.alift, 0.001);
    }

    @Test
    void writesTheFourFilesAndReplacesTheSummaryRow(@TempDir Path dir) throws Exception {
        BusinessEval.run("PERFECT", perfect(small), small, dir);
        BusinessEval.run("PERFECT", perfect(small), small, dir);   // re-run: no duplicate row

        assertEquals(21, Files.readAllLines(dir.resolve("lift_PERFECT.csv")).size());        // header + 20 steps
        assertEquals(22, Files.readAllLines(dir.resolve("cost_PERFECT.csv")).size());        // header + 0..100%
        assertEquals(small.numInstances() + 1, Files.readAllLines(dir.resolve("call_list_PERFECT.csv")).size());
        List<String> summary = Files.readAllLines(dir.resolve(BusinessEval.SUMMARY_FILE));
        assertEquals(2, summary.size());
        assertTrue(Files.readAllLines(dir.resolve("call_list_PERFECT.csv")).get(1).endsWith(",yes"),
                "rank 1 must be a subscriber");
    }

    @Test
    void chronologicalSplitKeepsTheDateOrder() {
        Instances[] s = DriftExperiment.chronologicalSplit(raw, 0.8);
        assertEquals(raw.numInstances(), s[0].numInstances() + s[1].numInstances());
        assertEquals(Math.round(raw.numInstances() * 0.8), s[0].numInstances());
        assertEquals(raw.instance(0).toString(), s[0].instance(0).toString());
        assertEquals(raw.lastInstance().toString(), s[1].lastInstance().toString());
        assertTrue(s[0].equalHeaders(s[1]));
    }
}
