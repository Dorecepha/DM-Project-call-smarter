package vn.edu.hcmiu.bankmining;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertThrows;
import static org.junit.jupiter.api.Assertions.assertTrue;

import java.io.IOException;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.Collections;
import java.util.List;

import org.junit.jupiter.api.BeforeAll;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.io.TempDir;

import vn.edu.hcmiu.bankmining.data.DataLoader;
import vn.edu.hcmiu.bankmining.data.RawSchema;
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

    @Test
    void nominalValueOrderIsFixedByRawSchema() {
        RawSchema.NOMINAL_VALUES.forEach((name, values) -> {
            Attribute a = raw.attribute(name);
            assertTrue(a.isNominal(), name);
            List<String> got = new ArrayList<>();
            for (int v = 0; v < a.numValues(); v++) {
                got.add(a.value(v));
            }
            assertEquals(values, got, name);
        });
    }

    /** The header must not depend on the row order of the CSV (improvement plan A2). */
    @Test
    void headerDoesNotDependOnRowOrderOrSubset(@TempDir Path dir) throws Exception {
        List<String> lines = Files.readAllLines(PathUtil.requireFile("data/raw/bank-additional-full.csv"),
                StandardCharsets.UTF_8);
        List<String> rows = new ArrayList<>(lines.subList(lines.size() - 300, lines.size()));
        Collections.reverse(rows);   // last 300 calls, newest first: different first-seen order
        rows.add(0, lines.get(0));
        Path csv = dir.resolve("reordered.csv");
        Files.write(csv, rows, StandardCharsets.UTF_8);

        Instances small = DataLoader.loadCsv(csv);
        assertEquals(300, small.numInstances());
        assertTrue(raw.equalHeaders(small), raw.equalHeadersMsg(small));
    }

    @Test
    void unknownNominalValueFailsWithClearMessage(@TempDir Path dir) throws Exception {
        List<String> lines = Files.readAllLines(PathUtil.requireFile("data/raw/bank-additional-full.csv"),
                StandardCharsets.UTF_8);
        List<String> rows = new ArrayList<>(lines.subList(0, 20));
        rows.set(5, rows.get(5).replace("\"may\"", "\"jan\""));
        Path csv = dir.resolve("jan.csv");
        Files.write(csv, rows, StandardCharsets.UTF_8);

        IOException e = assertThrows(IOException.class, () -> DataLoader.loadCsv(csv));
        assertTrue(e.getMessage().contains("month") && e.getMessage().contains("jan"), e.getMessage());
    }

    /** loadCsv must close the file (on Windows an open file cannot be deleted) and keep the relation name. */
    @Test
    void csvIsClosedAfterLoadingAndRelationNamedAfterFile(@TempDir Path dir) throws Exception {
        List<String> lines = Files.readAllLines(PathUtil.requireFile("data/raw/bank-additional-full.csv"),
                StandardCharsets.UTF_8);
        Path csv = dir.resolve("calls.csv");
        Files.write(csv, lines.subList(0, 50), StandardCharsets.UTF_8);

        Instances d = DataLoader.loadCsv(csv);
        assertEquals("calls", d.relationName());
        Files.delete(csv);   // throws on Windows if the loader left the file open
        assertEquals("bank-additional-full", raw.relationName());
    }
}
