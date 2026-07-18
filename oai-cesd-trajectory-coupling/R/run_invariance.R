#!/usr/bin/env Rscript

suppressPackageStartupMessages(library(lavaan))

args <- commandArgs(trailingOnly = TRUE)
if (length(args) != 2) stop("Usage: Rscript R/run_invariance.R <sem_input_dir> <output_dir>")
input_dir <- normalizePath(args[1], mustWork = TRUE)
output_dir <- args[2]
dir.create(output_dir, recursive = TRUE, showWarnings = FALSE)

domains <- list(
  somatic = c(1, 2, 5, 7, 11, 13, 20),
  depressed = c(3, 6, 9, 10, 14, 17, 18),
  positive_loss = c(4, 8, 12, 16)
)
n_waves <- 9

item_col <- function(item, time) sprintf("i%02d_t%d", item, time)
factor_name <- function(domain, time) sprintf("%s_f%d", domain, time)

build_model <- function(domain, items, level) {
  lines <- c()
  for (time in 0:(n_waves - 1)) {
    terms <- c()
    for (item in items) {
      column <- item_col(item, time)
      if (level %in% c("metric", "scalar")) {
        terms <- c(terms, sprintf("load_i%02d*%s", item, column))
      } else {
        terms <- c(terms, column)
      }
    }
    lines <- c(lines, sprintf("%s =~ %s", factor_name(domain, time), paste(terms, collapse = " + ")))
  }

  # Longitudinal correlated uniquenesses for identical CES-D items across all waves.
  for (item in items) {
    for (time in 0:(n_waves - 2)) {
      for (later in (time + 1):(n_waves - 1)) {
        lines <- c(
          lines,
          sprintf("%s ~~ %s", item_col(item, time), item_col(item, later))
        )
      }
    }
  }

  if (level == "scalar") {
    for (item in items) {
      for (time in 0:(n_waves - 1)) {
        column <- item_col(item, time)
        lines <- c(
          lines,
          sprintf(
            "%s | thr_i%02d_1*t1 + thr_i%02d_2*t2 + thr_i%02d_3*t3",
            column, item, item, item
          )
        )
      }
    }
    lines <- c(lines, sprintf("%s ~ 0*1", factor_name(domain, 0)))
    for (time in 1:(n_waves - 1)) {
      lines <- c(lines, sprintf("%s ~ 1", factor_name(domain, time)))
    }
  }
  paste(lines, collapse = "\n")
}

fit_rows <- list()
delta_rows <- list()

for (domain in names(domains)) {
  path <- file.path(input_dir, sprintf("invariance_%s_kl2.csv", domain))
  dat <- read.csv(path, check.names = FALSE)
  ordered_cols <- setdiff(names(dat), "id")
  for (column in ordered_cols) {
    dat[[column]] <- ordered(dat[[column]], levels = c(0, 1, 2, 3))
  }
  fits <- list()
  domain_rows <- list()
  for (level in c("configural", "metric", "scalar")) {
    model <- build_model(domain, domains[[domain]], level)
    writeLines(model, file.path(output_dir, sprintf("%s_%s.lav", domain, level)))
    fit <- tryCatch(
      cfa(
        model,
        data = dat,
        ordered = ordered_cols,
        estimator = "WLSMV",
        parameterization = "theta",
        std.lv = TRUE,
        meanstructure = TRUE,
        missing = "pairwise",
        control = list(iter.max = 30000, rel.tol = 1e-7)
      ),
      error = function(error) error
    )
    fits[[level]] <- fit
    if (inherits(fit, "error")) {
      row <- data.frame(
        domain = domain, model = level, n = nrow(dat), converged = FALSE,
        admissible = FALSE, error = conditionMessage(fit), cfi = NA, tli = NA,
        rmsea = NA, srmr = NA
      )
    } else {
      measures <- fitMeasures(fit, c("cfi.scaled", "tli.scaled", "rmsea.scaled", "srmr"))
      row <- data.frame(
        domain = domain, model = level, n = nrow(dat),
        converged = isTRUE(lavInspect(fit, "converged")),
        admissible = isTRUE(lavInspect(fit, "post.check")), error = "",
        cfi = unname(measures["cfi.scaled"]),
        tli = unname(measures["tli.scaled"]),
        rmsea = unname(measures["rmsea.scaled"]),
        srmr = unname(measures["srmr"])
      )
      write.csv(
        parameterEstimates(fit, standardized = TRUE),
        file.path(output_dir, sprintf("parameters_%s_%s.csv", domain, level)),
        row.names = FALSE
      )
    }
    domain_rows[[level]] <- row
    fit_rows[[length(fit_rows) + 1]] <- row
    cat(domain, level, "CFI", row$cfi, "RMSEA", row$rmsea, "\n")
  }
  for (comparison in list(c("configural", "metric"), c("metric", "scalar"))) {
    previous <- domain_rows[[comparison[1]]]
    current <- domain_rows[[comparison[2]]]
    delta_rows[[length(delta_rows) + 1]] <- data.frame(
      domain = domain,
      comparison = paste(comparison, collapse = "_to_"),
      cfi_change = current$cfi - previous$cfi,
      rmsea_change = current$rmsea - previous$rmsea,
      passes_delta_rule = isTRUE(previous$converged) && isTRUE(current$converged) &&
        isTRUE(previous$admissible) && isTRUE(current$admissible) &&
        !is.na(current$cfi) && !is.na(previous$cfi) &&
        (previous$cfi - current$cfi) <= 0.010 &&
        (current$rmsea - previous$rmsea) <= 0.015
    )
  }
}

fit_df <- do.call(rbind, fit_rows)
delta_df <- do.call(rbind, delta_rows)
write.csv(fit_df, file.path(output_dir, "fit_indices.csv"), row.names = FALSE)
write.csv(delta_df, file.path(output_dir, "delta_tests.csv"), row.names = FALSE)
