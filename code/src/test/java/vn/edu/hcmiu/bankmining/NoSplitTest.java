package vn.edu.hcmiu.bankmining;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertNull;
import static org.junit.jupiter.api.Assertions.assertTrue;

import java.nio.file.Files;
import java.nio.file.Path;
import java.nio.file.Paths;
import java.util.Map;

import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.io.TempDir;

import vn.edu.hcmiu.bankmining.data.DataLoader;
import vn.edu.hcmiu.bankmining.data.Preprocessor;
import vn.edu.hcmiu.bankmining.util.PathUtil;
import weka.core.Instances;

/** Improvement plan A3: {@code preprocess --no-split}. */
class NoSplitTest {

    @Test
    void outputIsNamedAfterTheCsv() {
        assertEquals("bank-additional-full.arff",
                Preprocessor.noSplitFileName(Paths.get("data/raw/bank-additional-full.csv")));
        assertEquals("calls.arff", Preprocessor.noSplitFileName(Paths.get("calls")));
    }

    @Test
    void noSplitFlagTakesNoValue() throws Exception {
        Map<String, String> o = Main.parseOptions(
                new String[] {"preprocess", "--input", "a.csv", "--no-split", "--out", "dir"});
        assertEquals("true", o.get("no-split"));
        assertEquals("dir", o.get("out"));
    }

    /** Done-when: the full UCI file gives 41,176 rows, with the same header as train.arff. */
    @Test
    void fullFileGivesAllCleanedRowsWithTrainHeader(@TempDir Path dir) throws Exception {
        Path csv = PathUtil.requireFile("data/raw/bank-additional-full.csv");
        Path out = dir.resolve(Preprocessor.noSplitFileName(csv));
        Instances all = Preprocessor.runNoSplit(csv, out);

        assertEquals(41176, all.numInstances());
        assertTrue(Files.isRegularFile(out));
        Instances back = DataLoader.loadArff(out);
        assertEquals(41176, back.numInstances());
        assertNull(back.attribute("duration"));

        Instances train = Preprocessor.split(Preprocessor.applyCleaningRules(DataLoader.loadCsv(csv)),
                Config.DEFAULT_TEST_RATIO, Config.SEED).train;
        assertTrue(train.equalHeaders(back), train.equalHeadersMsg(back));
    }

    @Test
    void cliWritesOneFile(@TempDir Path dir) {
        int code = Main.run(new String[] {"preprocess", "--input", "data/raw/bank-additional-full.csv",
                "--out", dir.toString(), "--no-split"});
        assertEquals(Main.EXIT_OK, code);
        assertTrue(Files.isRegularFile(dir.resolve("bank-additional-full.arff")));
        assertEquals(Main.EXIT_USAGE, Main.run(new String[] {"preprocess", "--input",
                "data/raw/bank-additional-full.csv", "--out", dir.toString(), "--no-split", "--seed", "2"}));
    }
}
