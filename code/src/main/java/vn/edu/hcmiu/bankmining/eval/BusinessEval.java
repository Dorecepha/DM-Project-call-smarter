package vn.edu.hcmiu.bankmining.eval;

import java.nio.file.Path;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.Comparator;
import java.util.List;
import java.util.Locale;

import vn.edu.hcmiu.bankmining.data.DataLoader;
import vn.edu.hcmiu.bankmining.model.CostConfig;
import vn.edu.hcmiu.bankmining.util.CsvFiles;
import weka.core.Instances;

/**
 * Business view of a model (decisions.md #16): rank the test clients by the predicted probability
 * of "yes" and ask "if we call only the top k%, how many subscribers do we reach, and what does it
 * cost?". This is how Moro, Cortez &amp; Rita (2014) judge their models: the share of subscribers
 * reached when the bank calls only half of its clients (theirs: 79%), and the area under the
 * cumulative lift curve (ALIFT).
 *
 * <p>Output files in {@code outDir} ({@code <MODEL>} = model name):
 * <ul>
 *   <li>{@code lift_<MODEL>.csv}: k = 5%, 10%, &hellip;, 100% of clients called &rarr; subscribers
 *       reached, share of all subscribers reached (cumulative gain) and lift (= gain / k);</li>
 *   <li>{@code cost_<MODEL>.csv}: cost per client when calling the top k%, for every cost ratio in
 *       {@link CostConfig#RATIO_SWEEP} (in units of one wasted call);</li>
 *   <li>{@code call_list_<MODEL>.csv}: the ranked call list (rank, row in the test file, p_yes,
 *       actual y); clients with the same p_yes are listed in file order;</li>
 *   <li>{@code business.csv}: one summary row per model (re-running replaces the row).</li>
 * </ul>
 * Only the ranking matters here, so this works for any model that outputs probabilities.
 */
public final class BusinessEval {

    public static final String SUMMARY_FILE = "business.csv";

    private BusinessEval() {
    }

    /** The numbers of the summary row (also printed by {@code evaluate}). */
    public static final class Summary {
        public final String model;
        public final int clients;
        public final int subscribers;
        /** Share of all subscribers reached when calling the top 10%, 20%, 50% of clients. */
        public final double reachedAt10;
        public final double reachedAt20;
        public final double reachedAt50;
        public final double liftAt10;
        /** Area under the cumulative gain curve: 0.5 = random order, 1 = perfect (the paper's ALIFT). */
        public final double alift;
        /** For each ratio in {@link CostConfig#RATIO_SWEEP}: the cheapest share of clients to call and its cost. */
        public final double[] bestShare;
        public final double[] bestCost;

        Summary(String model, int clients, int subscribers, double reachedAt10, double reachedAt20,
                double reachedAt50, double liftAt10, double alift, double[] bestShare, double[] bestCost) {
            this.model = model;
            this.clients = clients;
            this.subscribers = subscribers;
            this.reachedAt10 = reachedAt10;
            this.reachedAt20 = reachedAt20;
            this.reachedAt50 = reachedAt50;
            this.liftAt10 = liftAt10;
            this.alift = alift;
            this.bestShare = bestShare;
            this.bestCost = bestCost;
        }

        static String header() {
            StringBuilder h = new StringBuilder(
                    "model,clients,subscribers,reached_at_10,reached_at_20,reached_at_50,lift_at_10,alift");
            for (double r : CostConfig.RATIO_SWEEP) {
                h.append(String.format(Locale.ROOT, ",best_share_ratio_%s,cost_per_client_ratio_%s", fmt(r), fmt(r)));
            }
            return h.toString();
        }

        String toCsvRow() {
            StringBuilder b = new StringBuilder(String.format(Locale.ROOT, "%s,%d,%d,%.4f,%.4f,%.4f,%.4f,%.4f",
                    model, clients, subscribers, reachedAt10, reachedAt20, reachedAt50, liftAt10, alift));
            for (int i = 0; i < bestShare.length; i++) {
                b.append(String.format(Locale.ROOT, ",%.4f,%.4f", bestShare[i], bestCost[i]));
            }
            return b.toString();
        }
    }

    /**
     * Writes the four outputs for one model and returns the summary.
     *
     * @param pYes predicted probability of "yes" for every row of {@code test}, in file order
     *             (from {@link HoldoutResult#pYes})
     */
    public static Summary run(String modelName, double[] pYes, Instances test, Path outDir) throws Exception {
        int n = test.numInstances();
        if (pYes.length != n) {
            throw new IllegalArgumentException(pYes.length + " probabilities for " + n + " test rows");
        }
        int yes = DataLoader.positiveClassIndex(test);
        boolean[] actualYes = new boolean[n];
        int subscribers = 0;
        for (int i = 0; i < n; i++) {
            actualYes[i] = (int) test.instance(i).classValue() == yes;
            subscribers += actualYes[i] ? 1 : 0;
        }
        if (subscribers == 0) {
            throw new IllegalArgumentException("The test file has no 'yes' rows");
        }

        // Rank: highest probability first; ties keep file order, so the result is reproducible.
        Integer[] order = new Integer[n];
        for (int i = 0; i < n; i++) {
            order[i] = i;
        }
        Arrays.sort(order, Comparator.comparingDouble((Integer i) -> -pYes[i]).thenComparingInt(i -> i));

        // reached[c] = subscribers among the first c clients called (c = 0..n). Clients with the
        // same probability (common for a tree: one value per leaf) have no order between them, so
        // each tied group counts at its expected value: its subscribers are spread evenly over its
        // positions. Otherwise the file order (= date order, with a rising yes-rate) would decide.
        double[] reached = new double[n + 1];
        int g = 0;
        while (g < n) {
            int end = g;
            int groupYes = 0;
            while (end < n && pYes[order[end]] == pYes[order[g]]) {
                groupYes += actualYes[order[end]] ? 1 : 0;
                end++;
            }
            double perRow = (double) groupYes / (end - g);
            for (int c = g + 1; c <= end; c++) {
                reached[c] = reached[c - 1] + perRow;
            }
            g = end;
        }

        writeCallList(modelName, order, pYes, actualYes, outDir);
        writeLift(modelName, reached, subscribers, outDir);
        writeCost(modelName, reached, subscribers, outDir);

        // ALIFT: trapezoid area under (share called, share of subscribers reached), step 1/n.
        double area = 0;
        for (int c = 1; c <= n; c++) {
            area += (reached[c - 1] + reached[c]) / 2.0;
        }
        double alift = area / subscribers / n;

        double[] bestShare = new double[CostConfig.RATIO_SWEEP.length];
        double[] bestCost = new double[CostConfig.RATIO_SWEEP.length];
        for (int r = 0; r < CostConfig.RATIO_SWEEP.length; r++) {
            int best = 0;
            for (int c = 1; c <= n; c++) {
                if (cost(c, reached[c], subscribers, n, CostConfig.RATIO_SWEEP[r])
                        < cost(best, reached[best], subscribers, n, CostConfig.RATIO_SWEEP[r])) {
                    best = c;
                }
            }
            bestShare[r] = (double) best / n;
            bestCost[r] = cost(best, reached[best], subscribers, n, CostConfig.RATIO_SWEEP[r]);
        }

        Summary s = new Summary(modelName, n, subscribers,
                share(reached, 0.10, subscribers), share(reached, 0.20, subscribers),
                share(reached, CostConfig.CONTACT_BUDGET, subscribers),
                share(reached, 0.10, subscribers) / 0.10, alift, bestShare, bestCost);
        CsvFiles.upsert(outDir.resolve(SUMMARY_FILE), Summary.header(), List.of(s.toCsvRow()), 1);
        return s;
    }

    /** Share of all subscribers among the first {@code round(fraction * n)} clients called. */
    static double share(double[] reached, double fraction, int subscribers) {
        int n = reached.length - 1;
        return reached[(int) Math.round(fraction * n)] / subscribers;
    }

    /**
     * Cost per client when the first {@code called} clients are called: every call to a
     * non-subscriber is a wasted call (cost 1) and every subscriber not called is a miss (cost
     * {@code ratio}).
     */
    static double cost(int called, double reached, int subscribers, int n, double ratio) {
        double wasted = called - reached;
        double missed = subscribers - reached;
        return (CostConfig.WASTED_CALL * wasted + ratio * missed) / n;
    }

    private static void writeLift(String model, double[] reached, int subscribers, Path outDir) throws Exception {
        int n = reached.length - 1;
        List<String> rows = new ArrayList<>();
        for (int pct = 5; pct <= 100; pct += 5) {
            int called = (int) Math.round(pct / 100.0 * n);
            double gain = reached[called] / subscribers;
            rows.add(String.format(Locale.ROOT, "%.2f,%d,%.1f,%.4f,%.4f",
                    pct / 100.0, called, reached[called], gain, gain / (pct / 100.0)));
        }
        CsvFiles.write(outDir.resolve("lift_" + model + ".csv"),
                "share_called,clients_called,subscribers_reached,share_of_subscribers_reached,lift", rows);
    }

    private static void writeCost(String model, double[] reached, int subscribers, Path outDir) throws Exception {
        int n = reached.length - 1;
        StringBuilder header = new StringBuilder("share_called,clients_called");
        for (double r : CostConfig.RATIO_SWEEP) {
            header.append(",cost_per_client_ratio_").append(fmt(r));
        }
        List<String> rows = new ArrayList<>();
        for (int pct = 0; pct <= 100; pct += 5) {
            int called = (int) Math.round(pct / 100.0 * n);
            StringBuilder b = new StringBuilder(String.format(Locale.ROOT, "%.2f,%d", pct / 100.0, called));
            for (double r : CostConfig.RATIO_SWEEP) {
                b.append(String.format(Locale.ROOT, ",%.4f", cost(called, reached[called], subscribers, n, r)));
            }
            rows.add(b.toString());
        }
        CsvFiles.write(outDir.resolve("cost_" + model + ".csv"), header.toString(), rows);
    }

    private static void writeCallList(String model, Integer[] order, double[] pYes, boolean[] actualYes,
            Path outDir) throws Exception {
        List<String> rows = new ArrayList<>(order.length);
        for (int rank = 0; rank < order.length; rank++) {
            int row = order[rank];
            rows.add(String.format(Locale.ROOT, "%d,%d,%.6f,%s",
                    rank + 1, row + 1, pYes[row], actualYes[row] ? "yes" : "no"));
        }
        CsvFiles.write(outDir.resolve("call_list_" + model + ".csv"), "rank,row,p_yes,actual_y", rows);
    }

    /** 5.0 -> "5", 2.5 -> "2.5" (for column names). */
    private static String fmt(double r) {
        return r == Math.rint(r) ? String.valueOf((long) r) : String.valueOf(r);
    }
}
