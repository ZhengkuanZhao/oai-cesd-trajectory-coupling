#!/usr/bin/env Rscript

suppressPackageStartupMessages(library(lavaan))

args <- commandArgs(trailingOnly = TRUE)
if (length(args) != 2) stop("Usage: Rscript R/run_riclpm.R <sem_input_dir> <output_dir>")
input_dir <- normalizePath(args[1], mustWork = TRUE)
output_dir <- args[2]
dir.create(output_dir, recursive = TRUE, showWarnings = FALSE)

domains <- c("somatic", "depressed", "positive_loss", "interpersonal")
n_waves <- 9

build_model <- function(domain) {
  y <- paste0(domain, "_t", 0:(n_waves - 1))
  x <- paste0("womac_total_worst_t", 0:(n_waves - 1))
  wy <- paste0("wy", 0:(n_waves - 1))
  wx <- paste0("wx", 0:(n_waves - 1))
  lines <- c(
    paste0("RI_y =~ ", paste(paste0("1*", y), collapse = " + ")),
    paste0("RI_x =~ ", paste(paste0("1*", x), collapse = " + "))
  )
  for (time in 0:(n_waves - 1)) {
    lines <- c(
      lines,
      sprintf("%s =~ 1*%s", wy[time + 1], y[time + 1]),
      sprintf("%s =~ 1*%s", wx[time + 1], x[time + 1]),
      sprintf("%s ~~ 0*%s", y[time + 1], y[time + 1]),
      sprintf("%s ~~ 0*%s", x[time + 1], x[time + 1]),
      sprintf("%s ~~ %s", wy[time + 1], wx[time + 1])
    )
  }
  for (time in 1:(n_waves - 1)) {
    lines <- c(
      lines,
      sprintf("%s ~ ar_y*%s + knee_to_mood*%s", wy[time + 1], wy[time], wx[time]),
      sprintf("%s ~ ar_x*%s + mood_to_knee*%s", wx[time + 1], wx[time], wy[time])
    )
  }
  lines <- c(lines, "RI_y ~~ RI_x")
  for (latent in c(wy, wx)) {
    lines <- c(lines, sprintf("RI_y ~~ 0*%s", latent), sprintf("RI_x ~~ 0*%s", latent))
  }
  paste(lines, collapse = "\n")
}

extract_label <- function(parameters, standardized, label, domain, sample_name, fit) {
  selected <- parameters[parameters$label == label, ]
  selected_std <- standardized[standardized$label == label, ]
  if (nrow(selected) == 0 || nrow(selected_std) == 0) {
    return(data.frame(sample = sample_name, domain = domain, parameter = label))
  }
  first <- selected[1, ]
  first_std <- selected_std[1, ]
  data.frame(
    sample = sample_name,
    domain = domain,
    parameter = label,
    estimate = first$est,
    se = first$se,
    z = first$z,
    p = first$pvalue,
    ci_low = first_std$ci.lower,
    ci_high = first_std$ci.upper,
    standardized = first_std$est.std,
    n_total = lavInspect(fit, "ntotal")
  )
}

fit_rows <- list()
path_rows <- list()

for (sample_name in c("kl2", "all_oai")) {
  input_path <- file.path(input_dir, paste0("riclpm_", sample_name, ".csv"))
  dat_all <- read.csv(input_path, check.names = FALSE)
  for (domain in domains) {
    observed <- c(
      paste0(domain, "_t", 0:(n_waves - 1)),
      paste0("womac_total_worst_t", 0:(n_waves - 1))
    )
    dat <- dat_all[, observed]
    for (column in observed) {
      values <- dat[[column]]
      dat[[column]] <- (values - mean(values, na.rm = TRUE)) / sd(values, na.rm = TRUE)
    }
    model <- build_model(domain)
    writeLines(model, file.path(output_dir, sprintf("model_%s_%s.lav", sample_name, domain)))
    fit <- tryCatch(
      lavaan(
        model,
        data = dat,
        estimator = "MLR",
        missing = "fiml",
        meanstructure = TRUE,
        int.ov.free = TRUE,
        int.lv.free = FALSE,
        auto.var = TRUE,
        auto.fix.first = FALSE,
        auto.cov.lv.x = TRUE,
        control = list(iter.max = 30000, rel.tol = 1e-8)
      ),
      error = function(error) error
    )
    if (inherits(fit, "error")) {
      fit_rows[[length(fit_rows) + 1]] <- data.frame(
        sample = sample_name, domain = domain, converged = FALSE,
        admissible = FALSE, error = conditionMessage(fit)
      )
      next
    }
    measures <- fitMeasures(
      fit,
      c("cfi.robust", "tli.robust", "rmsea.robust", "srmr", "aic", "bic")
    )
    fit_rows[[length(fit_rows) + 1]] <- data.frame(
      sample = sample_name,
      domain = domain,
      converged = isTRUE(lavInspect(fit, "converged")),
      admissible = isTRUE(lavInspect(fit, "post.check")),
      error = "",
      cfi = unname(measures["cfi.robust"]),
      tli = unname(measures["tli.robust"]),
      rmsea = unname(measures["rmsea.robust"]),
      srmr = unname(measures["srmr"]),
      aic = unname(measures["aic"]),
      bic = unname(measures["bic"]),
      n_total = lavInspect(fit, "ntotal")
    )
    parameters <- parameterEstimates(fit, standardized = TRUE)
    standardized <- standardizedSolution(
      fit, type = "std.all", se = TRUE, zstat = TRUE, pvalue = TRUE, ci = TRUE
    )
    write.csv(
      parameters,
      file.path(output_dir, sprintf("parameters_%s_%s.csv", sample_name, domain)),
      row.names = FALSE
    )
    for (label in c("knee_to_mood", "mood_to_knee", "ar_y", "ar_x")) {
      path_rows[[length(path_rows) + 1]] <- extract_label(
        parameters, standardized, label, domain, sample_name, fit
      )
    }
    ri <- standardized[
      standardized$op == "~~" &
        ((standardized$lhs == "RI_y" & standardized$rhs == "RI_x") |
           (standardized$lhs == "RI_x" & standardized$rhs == "RI_y")),
    ]
    if (nrow(ri) > 0) {
      path_rows[[length(path_rows) + 1]] <- data.frame(
        sample = sample_name, domain = domain, parameter = "ri_correlation",
        estimate = ri$est.std[1], se = ri$se[1], z = ri$z[1], p = ri$pvalue[1],
        ci_low = ri$ci.lower[1], ci_high = ri$ci.upper[1],
        standardized = ri$est.std[1], n_total = lavInspect(fit, "ntotal")
      )
    }
    cat(sample_name, domain, "CFI", measures["cfi.robust"], "RMSEA", measures["rmsea.robust"], "\n")
  }
}

write.csv(do.call(rbind, fit_rows), file.path(output_dir, "fit_indices.csv"), row.names = FALSE)
write.csv(do.call(rbind, path_rows), file.path(output_dir, "key_paths.csv"), row.names = FALSE)
