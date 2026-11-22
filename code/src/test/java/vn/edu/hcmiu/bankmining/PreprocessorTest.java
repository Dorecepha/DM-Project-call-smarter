package vn.edu.hcmiu.bankmining;

import java.nio.file.Path;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertNull;
import org.junit.jupiter.api.BeforeAll;
import org.junit.jupiter.api.Test;

import vn.edu.hcmiu.bankmining.data.DataLoader;
import vn.edu.hcmiu.bankmining.data.Preprocessor;
import vn.edu.hcmiu.bankmining.util.PathUtil;
import weka.core.Instances;

class PreprocessorTest {

    private static Instances raw;

    @BeforeAll
    static void load() throws Exception {
        // Maven runs tests with code/ as the working directory.
        Path csv = PathUtil.requireFile("data/raw/bank-additional-full.csv");
        raw = DataLoader.loadCsv(csv);
    }

    @Test
    void cleaningRemovesDuplicatesAndDropsDuration() throws Exception {
        Instances cleaned = Preprocessor.applyCleaningRules(raw);

        assertEquals(41176, cleaned.numInstances());
        assertEquals(20, cleaned.numAttributes());
        assertNull(cleaned.attribute("duration"));
        assertEquals("y", cleaned.classAttribute().name());
    }
}