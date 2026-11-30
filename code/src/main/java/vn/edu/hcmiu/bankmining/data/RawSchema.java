package vn.edu.hcmiu.bankmining.data;

import java.util.Collections;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;

/**
 * The fixed list of allowed values for every nominal column of the raw UCI CSV, in the order they
 * have in the frozen {@code train.arff} (SHA-256 {@code 9d9812f2…}, eda/b3_freeze/machine.txt).
 *
 * <p>Without this list Weka's CSV reader orders each column's values as they first appear in the
 * file, so a different CSV (a re-ordered file, a sample, a grader's own test file) would give a
 * different ARFF header, and a model trained on one header cannot score data with another. Fixing
 * the order here keeps every header identical to {@code train.arff}, and a value outside the list
 * stops {@code preprocess} with a clear message instead of silently creating a new category.
 *
 * <p>The order is the first-appearance order in {@code bank-additional-full.csv}, which is why it
 * looks unsorted (e.g. {@code month} starts with {@code may}). Do not sort it: that would change
 * the header and the hash of {@code train.arff}. Allowed values: docs/data-contract.md.
 */
public final class RawSchema {

    private RawSchema() {
    }

    /** Column name &rarr; allowed values, in header order. */
    public static final Map<String, List<String>> NOMINAL_VALUES;

    static {
        Map<String, List<String>> m = new LinkedHashMap<>();
        m.put("job", List.of("housemaid", "services", "admin.", "blue-collar", "technician", "retired",
                "management", "unemployed", "self-employed", "unknown", "entrepreneur", "student"));
        m.put("marital", List.of("married", "single", "divorced", "unknown"));
        m.put("education", List.of("basic.4y", "high.school", "basic.6y", "basic.9y", "professional.course",
                "unknown", "university.degree", "illiterate"));
        m.put("default", List.of("no", "unknown", "yes"));
        m.put("housing", List.of("no", "yes", "unknown"));
        m.put("loan", List.of("no", "yes", "unknown"));
        m.put("contact", List.of("telephone", "cellular"));
        m.put("month", List.of("may", "jun", "jul", "aug", "oct", "nov", "dec", "mar", "apr", "sep"));
        m.put("day_of_week", List.of("mon", "tue", "wed", "thu", "fri"));
        m.put("poutcome", List.of("nonexistent", "failure", "success"));
        m.put("y", List.of("no", "yes"));
        NOMINAL_VALUES = Collections.unmodifiableMap(m);
    }

    /** The lists in the form Weka's {@code CSVLoader.setNominalLabelSpecs} expects: {@code "name:v1,v2,..."}. */
    static String[] labelSpecs() {
        return NOMINAL_VALUES.entrySet().stream()
                .map(e -> e.getKey() + ":" + String.join(",", e.getValue()))
                .toArray(String[]::new);
    }
}
