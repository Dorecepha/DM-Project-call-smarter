package vn.edu.hcmiu.bankmining;

import java.nio.file.Path;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertFalse;
import static org.junit.jupiter.api.Assertions.assertNull;
import static org.junit.jupiter.api.Assertions.assertThrows;
import static org.junit.jupiter.api.Assertions.assertTrue;
import org.junit.jupiter.api.BeforeAll;
import org.junit.jupiter.api.Test;

import vn.edu.hcmiu.bankmining.data.DataLoader;
import vn.edu.hcmiu.bankmining.data.Preprocessor;
import vn.edu.hcmiu.bankmining.util.PathUtil;
import weka.core.Attribute;
import weka.core.Instance;
import weka.core.Instances;

class PreprocessorTest {

    private static Instances raw;
    private static Instances cleaned;

    @BeforeAll
    static void load() throws Exception {
        // Maven runs tests with code/ as the working directory.
        Path csv = PathUtil.requireFile("data/raw/bank-additional-full.csv");
        raw = DataLoader.loadCsv(csv);
        cleaned = Preprocessor.applyCleaningRules(raw);   // run the cleaning once for all tests
    }

    @Test
    void cleaningRemovesDuplicatesDropsDurationAndRecodesPdays() throws Exception {
        assertEquals(41176, cleaned.numInstances());
        assertEquals(20, cleaned.numAttributes());
        assertNull(cleaned.attribute("duration"));
        assertEquals("y", cleaned.classAttribute().name());

        Attribute pdays = cleaned.attribute("pdays");
        assertTrue(pdays.isNumeric());
        int pdaysIdx = pdays.index();
        int missingCount = 0;
        for (int i = 0; i < cleaned.numInstances(); i++) {
            Instance row = cleaned.instance(i);
            if (row.isMissing(pdaysIdx)) {
                missingCount++;
            } else {
                assertFalse(row.value(pdaysIdx) == 999.0);
            }
        }
        assertEquals(39661, missingCount);
    }

    @Test
    void splitSharesFullHeadersIncludingRareNominalValues() throws Exception {
        Preprocessor.Split split = Preprocessor.split(cleaned, Config.DEFAULT_TEST_RATIO, Config.SEED);

        assertTrue(split.train.equalHeaders(split.test));
        Attribute defaultAttr = split.test.attribute("default");
        assertEquals(3, defaultAttr.numValues());
        assertTrue(defaultAttr.indexOfValue("yes") >= 0);
    }

    @Test
    void cleaningFailsLoudlyWhenARawColumnIsMissing() {
        // e.g. a file that was already cleaned: silently skipping the rule could hide a leak
        Instances noDuration = new Instances(raw, 0);
        noDuration.deleteAttributeAt(noDuration.attribute("duration").index());
        assertThrows(IllegalArgumentException.class, () -> Preprocessor.applyCleaningRules(noDuration));
    }
}
