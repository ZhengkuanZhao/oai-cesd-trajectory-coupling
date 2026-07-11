#!/usr/bin/env Rscript

suppressPackageStartupMessages({
  library(lavaan)
  library(readr)
  library(dplyr)
})

out_dir <- "/Users/zhaozhengkuan/Desktop/oai 2/oai 2/files (1)/Ordinal_WLSMV_TVC_Confounding_20260618"
data_dir <- file.path(out_dir, "data")
tables_dir <- file.path(out_dir, "tables")
models_dir <- file.path(out_dir, "models")
logs_dir <- file.path(out_dir, "logs")
dir.create(tables_dir, recursive = TRUE, showWarnings = FALSE)
dir.create(models_dir, recursive = TRUE, showWarnings = FALSE)
dir.create(logs_dir, recursive = TRUE, showWarnings = FALSE)

log_file <- file.path(logs_dir, "lavaan_wlsmv_invariance.log")
if (file.exists(log_file)) file.remove(log_file)
log_msg <- function(...) {
  line <- paste0("[", format(Sys.time(), "%Y-%m-%d %H:%M:%S"), "] ", paste(..., collapse = " "))
  cat(line, "\n")
  cat(line, "\n", file = log_file, append = TRUE)
}

domains <- list(
  somatic = c(2, 5, 7, 11, 13, 20),
  depressed_affect = c(1, 3, 6, 9, 10, 14, 17, 18),
  positive_loss = c(4, 8, 12, 16),
  interpersonal = c(15, 19)
)
n_waves <- 9

item_col <- function(item, t) sprintf("i%02d_t%d", item, t)
factor_name <- function(domain, t) paste0(domain, "_F", t)

build_model <- function(domain, items, level) {
  lines <- c()
  for (t in 0:(n_waves - 1)) {
    f <- factor_name(domain, t)
    terms <- c()
    for (item in items) {
      col <- item_col(item, t)
      if (level %in% c("metric", "scalar")) {
        terms <- c(terms, paste0("l_i", sprintf("%02d", item), "*", col))
      } else {
        terms <- c(terms, col)
      }
    }
    lines <- c(lines, paste0(f, " =~ ", paste(terms, collapse = " + ")))
  }

  if (level == "scalar") {
    for (item in items) {
      for (t in 0:(n_waves - 1)) {
        col <- item_col(item, t)
        thresholds <- paste0(
          c(
            paste0("thr_i", sprintf("%02d", item), "_1*t1"),
            paste0("thr_i", sprintf("%02d", item), "_2*t2"),
            paste0("thr_i", sprintf("%02d", item), "_3*t3")
          ),
          collapse = " + "
        )
        lines <- c(lines, paste0(col, " | ", thresholds))
      }
    }
    lines <- c(lines, paste0(factor_name(domain, 0), " ~ 0*1"))
    for (t in 1:(n_waves - 1)) {
      lines <- c(lines, paste0(factor_name(domain, t), " ~ 1"))
    }
  }
  paste(lines, collapse = "\n")
}

fit_one <- function(domain, level, dat, ordered_cols) {
  model <- build_model(domain, domains[[domain]], level)
  model_path <- file.path(models_dir, paste0("lavaan_wlsmv_", domain, "_", level, ".lav"))
  writeLines(model, model_path)
  fit <- tryCatch(
    {
      cfa(
        model,
        data = dat,
        ordered = ordered_cols,
        estimator = "WLSMV",
        parameterization = "theta",
        std.lv = TRUE,
        meanstructure = TRUE,
        missing = "listwise",
        control = list(iter.max = 20000, rel.tol = 1e-6)
      )
    },
    error = function(e) e
  )
  fit
}

get_fit <- function(fit, domain, level, n_complete) {
  if (inherits(fit, "error")) {
    return(data.frame(
      domain = domain,
      model = level,
      n_complete = n_complete,
      converged = FALSE,
      admissible = FALSE,
      error = conditionMessage(fit),
      chisq_scaled = NA_real_,
      df_scaled = NA_real_,
      cfi_scaled = NA_real_,
      tli_scaled = NA_real_,
      rmsea_scaled = NA_real_,
      srmr = NA_real_,
      stringsAsFactors = FALSE
    ))
  }
  conv <- tryCatch(lavInspect(fit, "converged"), error = function(e) FALSE)
  post <- tryCatch(lavInspect(fit, "post.check"), error = function(e) NA)
  meas <- tryCatch(
    fitMeasures(fit, c("chisq.scaled", "df.scaled", "cfi.scaled", "tli.scaled", "rmsea.scaled", "srmr")),
    error = function(e) rep(NA_real_, 6)
  )
  data.frame(
    domain = domain,
    model = level,
    n_complete = n_complete,
    converged = isTRUE(conv),
    admissible = isTRUE(post),
    error = "",
    chisq_scaled = unname(meas["chisq.scaled"]),
    df_scaled = unname(meas["df.scaled"]),
    cfi_scaled = unname(meas["cfi.scaled"]),
    tli_scaled = unname(meas["tli.scaled"]),
    rmsea_scaled = unname(meas["rmsea.scaled"]),
    srmr = unname(meas["srmr"]),
    stringsAsFactors = FALSE
  )
}

save_params <- function(fit, domain, level) {
  if (!inherits(fit, "error")) {
    pe <- tryCatch(parameterEstimates(fit, standardized = TRUE), error = function(e) NULL)
    if (!is.null(pe)) {
      write_csv(pe, file.path(tables_dir, paste0("lavaan_parameters_", domain, "_", level, ".csv")))
    }
  }
}

delta_row <- function(prev, curr, comparison) {
  data.frame(
    domain = curr$domain,
    comparison = comparison,
    n_complete = curr$n_complete,
    cfi_prev = prev$cfi_scaled,
    cfi_curr = curr$cfi_scaled,
    cfi_loss = prev$cfi_scaled - curr$cfi_scaled,
    rmsea_prev = prev$rmsea_scaled,
    rmsea_curr = curr$rmsea_scaled,
    rmsea_increase = curr$rmsea_scaled - prev$rmsea_scaled,
    passes_delta_rule = isTRUE(prev$converged) && isTRUE(curr$converged) &&
      isTRUE(prev$admissible) && isTRUE(curr$admissible) &&
      !is.na(prev$cfi_scaled) && !is.na(curr$cfi_scaled) &&
      !is.na(prev$rmsea_scaled) && !is.na(curr$rmsea_scaled) &&
      (prev$cfi_scaled - curr$cfi_scaled) <= 0.010 &&
      (curr$rmsea_scaled - prev$rmsea_scaled) <= 0.015,
    stringsAsFactors = FALSE
  )
}

lrt_row <- function(f1, f2, domain, comparison) {
  if (inherits(f1, "error") || inherits(f2, "error")) {
    return(data.frame(domain = domain, comparison = comparison, lrt_error = "fit_error"))
  }
  out <- tryCatch(as.data.frame(lavTestLRT(f1, f2)), error = function(e) e)
  if (inherits(out, "error")) {
    return(data.frame(domain = domain, comparison = comparison, lrt_error = conditionMessage(out)))
  }
  out$domain <- domain
  out$comparison <- comparison
  out
}

fit_rows <- list()
delta_rows <- list()
lrt_rows <- list()

log_msg("Starting lavaan ordinal WLSMV invariance")
for (domain in names(domains)) {
  log_msg("Reading domain", domain)
  path <- file.path(data_dir, paste0("lavaan_ordinal_items_", domain, ".csv"))
  dat <- read_csv(path, show_col_types = FALSE)
  ordered_cols <- setdiff(names(dat), "id")
  for (col in ordered_cols) {
    dat[[col]] <- ordered(dat[[col]], levels = c(0, 1, 2, 3))
  }
  log_msg(domain, "n=", nrow(dat), "ordered indicators=", length(ordered_cols))

  fits <- list()
  for (level in c("configural", "metric", "scalar")) {
    log_msg("Fitting", domain, level)
    fits[[level]] <- fit_one(domain, level, dat, ordered_cols)
    fr <- get_fit(fits[[level]], domain, level, nrow(dat))
    fit_rows[[length(fit_rows) + 1]] <- fr
    save_params(fits[[level]], domain, level)
    log_msg(
      domain, level,
      "converged=", fr$converged,
      "admissible=", fr$admissible,
      "CFI=", round(fr$cfi_scaled, 4),
      "RMSEA=", round(fr$rmsea_scaled, 4)
    )
  }

  cfg <- get_fit(fits[["configural"]], domain, "configural", nrow(dat))
  met <- get_fit(fits[["metric"]], domain, "metric", nrow(dat))
  sca <- get_fit(fits[["scalar"]], domain, "scalar", nrow(dat))
  delta_rows[[length(delta_rows) + 1]] <- delta_row(cfg, met, "configural_to_metric")
  delta_rows[[length(delta_rows) + 1]] <- delta_row(met, sca, "metric_to_scalar")
  lrt_rows[[length(lrt_rows) + 1]] <- lrt_row(fits[["configural"]], fits[["metric"]], domain, "configural_to_metric")
  lrt_rows[[length(lrt_rows) + 1]] <- lrt_row(fits[["metric"]], fits[["scalar"]], domain, "metric_to_scalar")
}

fit_df <- do.call(rbind, fit_rows)
delta_df <- do.call(rbind, delta_rows)
lrt_df <- dplyr::bind_rows(lrt_rows)

write_csv(fit_df, file.path(tables_dir, "lavaan_wlsmv_fit_indices.csv"))
write_csv(delta_df, file.path(tables_dir, "lavaan_wlsmv_delta_tests.csv"))
write_csv(lrt_df, file.path(tables_dir, "lavaan_wlsmv_lrt_tests.csv"))

summary_df <- delta_df
write_csv(summary_df, file.path(tables_dir, "lavaan_wlsmv_invariance_decisions.csv"))

log_msg("Completed lavaan ordinal WLSMV invariance")
