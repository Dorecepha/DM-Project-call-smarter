package vn.edu.hcmiu.bankmining.model;

import java.util.Arrays;
import java.util.Locale;

/**
 * Names of the models. The enum constant name is also the name of the binary model file
 * written by {@link ModelIO} (assignment requirement, e.g. {@code output/DECISIONTREE}).
 */
public enum ModelName {

    /** Step 2: J48 decision tree (decisions.md #13). */
    DECISIONTREE,

    /** Step 3: random forest, the second classifier (decisions.md #14). */
    RANDOMFOREST,

    /** Step 3: cost-sensitive random forest (decisions.md #15, #16). */
    COSTSENSITIVE;

    /** Parses a {@code --model} argument (case-insensitive) with a helpful error. */
    public static ModelName parse(String s) {
        try {
            return valueOf(s.trim().toUpperCase(Locale.ROOT));
        } catch (IllegalArgumentException | NullPointerException e) {
            throw new IllegalArgumentException("Unknown model '" + s + "'. Valid: "
                    + Arrays.toString(values()));
        }
    }
}
