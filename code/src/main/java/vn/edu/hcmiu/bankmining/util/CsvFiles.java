package vn.edu.hcmiu.bankmining.util;

import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;

/**
 * Small CSV helpers for the result files in {@code output/}. Values never contain commas (model
 * names, settings and numbers), so no quoting is needed.
 */
public final class CsvFiles {

    private CsvFiles() {
    }

    /**
     * Writes {@code rows} into {@code csv}, keeping one row per key. The key is the first
     * {@code keyColumns} columns (e.g. model and setting). A row whose key is already in the file
     * replaces the old row in place; new keys are added at the end; other rows stay as they are.
     * So re-running a command never duplicates rows.
     *
     * @throws IllegalStateException if the existing file has a different header (an older column
     *         set): delete or rename it and run again
     */
    public static void upsert(Path csv, String header, List<String> rows, int keyColumns) throws Exception {
        if (csv.getParent() != null) {
            Files.createDirectories(csv.getParent());
        }
        Map<String, String> byKey = new LinkedHashMap<>();
        if (Files.exists(csv) && Files.size(csv) > 0) {
            List<String> lines = Files.readAllLines(csv, StandardCharsets.UTF_8);
            if (!lines.get(0).equals(header)) {
                throw new IllegalStateException(csv + " has a different header than " + header
                        + "; delete or rename it and run again");
            }
            for (String line : lines.subList(1, lines.size())) {
                if (!line.isBlank()) {
                    byKey.put(key(line, keyColumns), line);
                }
            }
        }
        for (String row : rows) {
            byKey.put(key(row, keyColumns), row);
        }
        List<String> out = new ArrayList<>();
        out.add(header);
        out.addAll(byKey.values());
        Files.write(csv, out, StandardCharsets.UTF_8);
    }

    /** Writes a whole file (header + rows), replacing it. */
    public static void write(Path csv, String header, List<String> rows) throws Exception {
        if (csv.getParent() != null) {
            Files.createDirectories(csv.getParent());
        }
        List<String> out = new ArrayList<>();
        out.add(header);
        out.addAll(rows);
        Files.write(csv, out, StandardCharsets.UTF_8);
    }

    private static String key(String row, int keyColumns) {
        String[] f = row.split(",", keyColumns + 1);
        return String.join(",", java.util.Arrays.copyOf(f, keyColumns));
    }
}
