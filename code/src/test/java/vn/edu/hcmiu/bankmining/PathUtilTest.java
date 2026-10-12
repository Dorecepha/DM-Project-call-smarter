package vn.edu.hcmiu.bankmining;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertThrows;
import static org.junit.jupiter.api.Assertions.assertTrue;

import java.io.FileNotFoundException;
import java.nio.file.Path;
import java.nio.file.Paths;

import org.junit.jupiter.api.Test;

import vn.edu.hcmiu.bankmining.util.PathUtil;

class PathUtilTest {

    @Test
    void relativeAndAbsoluteResolveToSamePath() {
        String relative = "data/raw/../raw/bank-additional-full.csv";
        String absolute = Paths.get("").toAbsolutePath().resolve("data/raw/bank-additional-full.csv").toString();

        Path a = PathUtil.resolve(relative);
        Path b = PathUtil.resolve(absolute);

        assertTrue(a.isAbsolute());
        assertEquals(b, a);
    }

    @Test
    void missingFileGivesClearException() {
        FileNotFoundException e = assertThrows(FileNotFoundException.class,
                () -> PathUtil.requireFile("no/such/file.arff"));
        assertTrue(e.getMessage().contains("File not found"));
        assertTrue(e.getMessage().contains("no/such/file.arff"));
    }

    @Test
    void emptyPathIsRejected() {
        assertThrows(IllegalArgumentException.class, () -> PathUtil.resolve("  "));
    }
}
