# Ordinal CFA of the five BSSV constructs (WLSMV on polychoric correlations),
# matching the estimator family (DWLS) used by Salahange et al. (2024).
# Usage: Rscript R/cfa_lavaan.R outputs/items_analysis_sample.csv outputs/
suppressPackageStartupMessages({library(lavaan); library(semTools)})
args <- commandArgs(trailingOnly = TRUE)
inp <- ifelse(length(args) > 0, args[1], "outputs/items_analysis_sample.csv")
outdir <- ifelse(length(args) > 1, args[2], "outputs/")
d <- read.csv(inp)
items <- grep("^Q[0-9]+$", names(d), value = TRUE)
# the ordered= list must only name items present in each model; lavaan ignores unused ones

m_original <- '
K  =~ Q9 + Q10
A  =~ Q11 + Q12 + Q13 + Q14 + Q15 + Q16 + Q17 + Q18 + Q19 + Q20 + Q21 + Q22 + Q23
W  =~ Q24 + Q25 + Q26 + Q27
B  =~ Q28 + Q29 + Q30 + Q31 + Q32 + Q33
SE =~ Q34 + Q35 + Q36 + Q37 + Q38 + Q39 + Q40
'
# Theory-driven respecification tested as a sensitivity model only:
# attitude split into general values (Q11-Q13, Q23) and perceived threats (Q14-Q21),
# Q22 (own lifestyle impact) kept with values; argumentation items Q35/Q36 share
# method variance (same stem, political/social topic).
m_split <- '
K   =~ Q9 + Q10
Av  =~ Q11 + Q12 + Q13 + Q22 + Q23
At  =~ Q14 + Q15 + Q16 + Q17 + Q18 + Q19 + Q20 + Q21
W   =~ Q24 + Q25 + Q26 + Q27
B   =~ Q28 + Q29 + Q30 + Q31 + Q32 + Q33
SE  =~ Q34 + Q35 + Q36 + Q37 + Q38 + Q39 + Q40
Q35 ~~ Q36
'
fit_one <- function(model, name) {
  f <- cfa(model, data = d, ordered = items, estimator = "WLSMV", std.lv = TRUE)
  fm <- fitMeasures(f, c("chisq.scaled", "df.scaled", "pvalue.scaled", "cfi.scaled", "tli.scaled",
                         "rmsea.scaled", "rmsea.ci.lower.scaled", "rmsea.ci.upper.scaled", "srmr"))
  write.csv(data.frame(model = name, as.list(round(fm, 4)), n = lavInspect(f, "nobs")),
            file.path(outdir, paste0("cfa_wlsmv_fit_", name, ".csv")), row.names = FALSE)
  st <- standardizedSolution(f)
  write.csv(st[st$op %in% c("=~", "~~") & st$lhs != st$rhs | st$op == "=~", ],
            file.path(outdir, paste0("cfa_wlsmv_params_", name, ".csv")), row.names = FALSE)
  rel <- tryCatch(compRelSEM(f, ord.scale = TRUE), error = function(e) NA)
  write.csv(data.frame(factor = names(rel), omega = round(as.numeric(rel), 3)),
            file.path(outdir, paste0("cfa_wlsmv_omega_", name, ".csv")), row.names = FALSE)
  ht <- tryCatch(htmt(model, data = d, ordered = items), error = function(e) NA)
  if (!all(is.na(ht))) write.csv(round(ht, 3), file.path(outdir, paste0("cfa_wlsmv_htmt_", name, ".csv")))
  cat("\n==", name, "==\n"); print(round(fm, 3)); print(rel)
  invisible(f)
}
f1 <- fit_one(m_original, "original5")
f2 <- fit_one(m_split, "split_attitude")
# Sensitivity: self-efficacy without the adapted items Q39 and Q40
m_noadapt <- sub("SE =~ Q34 + Q35 + Q36 + Q37 + Q38 + Q39 + Q40", "SE =~ Q34 + Q35 + Q36 + Q37 + Q38", m_original, fixed = TRUE)
f3 <- fit_one(m_noadapt, "se_without_Q39_Q40")
