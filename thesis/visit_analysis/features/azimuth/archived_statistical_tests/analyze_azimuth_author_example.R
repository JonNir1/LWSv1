# Adapt the published visit-level MANOVA example to the LWS visit classes.
# Source: Landler, Ruxton & Malkemper (2026), doi:10.1111/2041-210x.70227
# Author code: Real_Example_Code_and_Data/Real_Example_birds.R, lines 39-49.
# Their Treatment*Exp_Sequence becomes CLASS; their Bird becomes subject.
# No experimental-sequence predictor is added to the LWS analysis.
# Run with base R only: Rscript this_script.R input.csv output.csv

args <- commandArgs(trailingOnly = TRUE)
stopifnot(length(args) == 2L, !file.exists(args[2]))
visits <- read.csv(args[1], stringsAsFactors = FALSE)
visits$subject <- factor(visits$subject)
visits$CLASS <- factor(visits$CLASS, levels = c("DIS", "LWS", "TR", "ID"))
stopifnot(!anyNA(visits), all(is.finite(visits$theta_rad)))
stopifnot(all(table(visits$subject, visits$CLASS) > 0L))

# This is the authors' MANOVA and error specification. Retain every stratum
# returned by R, rather than selecting a single p-value from unbalanced data.
fit <- manova(cbind(cos(theta_rad), sin(theta_rad)) ~ CLASS + Error(0 + subject),
              data = visits)
result <- summary(fit, intercept = TRUE)
print(result)

rows <- list()
for (stratum in names(result)) {
    stats <- result[[stratum]]$stats
    if (is.null(stats)) next
    for (term in rownames(stats)) {
        rows[[length(rows) + 1L]] <- data.frame(
            error_stratum = stratum,
            term = term,
            term_df = unname(stats[term, "Df"]),
            pillai_trace = unname(stats[term, "Pillai"]),
            approximate_F = unname(stats[term, "approx F"]),
            numerator_df = unname(stats[term, "num Df"]),
            denominator_df = unname(stats[term, "den Df"]),
            p_value = unname(stats[term, "Pr(>F)"]),
            n_subjects = nlevels(visits$subject),
            n_visits = nrow(visits),
            model = "cbind(cos(theta_rad), sin(theta_rad)) ~ CLASS + Error(0 + subject)",
            source_doi = "10.1111/2041-210x.70227",
            software = R.version.string,
            stringsAsFactors = FALSE)
    }
}
output <- do.call(rbind, rows)
write.csv(output, args[2], row.names = FALSE, na = "")
saved <- read.csv(args[2], stringsAsFactors = FALSE)
stopifnot(nrow(saved) == nrow(output), all.equal(saved$p_value, output$p_value))
