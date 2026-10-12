package vn.edu.hcmiu.bankmining;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertTrue;

import java.nio.file.Path;

import org.junit.jupiter.api.BeforeAll;
import org.junit.jupiter.api.Test;

import vn.edu.hcmiu.bankmining.data.DataLoader;
import vn.edu.hcmiu.bankmining.util.PathUtil;
import weka.core.Attribute;
import weka.core.Instances;

class DataLoaderTest {

    private static Instances raw;

    @BeforeAll
    static void load() throws Exception {
        // Maven runs tests with code/ as the working directory.
        Path csv = PathUtil.requireFile("data/raw/bank-additional-full.csv");
        raw = DataLoader.loadCsv(csv);
    }

    @Test
    void rawFileHasExpectedShape() {
        assertEquals(41188, raw.numInstances());
        assertEquals(21, raw.numAttributes());
    }

    @Test
    void classAttributeIsYWithNoAndYes() {
        Attribute cls = raw.classAttribute();
        assertEquals("y", cls.name());
        assertEquals(2, cls.numValues());
        assertEquals(raw.attribute("y").index(), raw.classIndex());
        assertTrue(cls.indexOfValue("no") >= 0);
        assertTrue(cls.indexOfValue("yes") >= 0);
    }
}
