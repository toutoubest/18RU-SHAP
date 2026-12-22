# cellMCD and DI: Raymaekers and Rousseeuw (2024, 2021).
# TSGS: Agostinelli et al. (2015) and Leung et al. (2017).
# Disable the cellWise pre-screen so each method receives the same data.
# Rscript r_baselines.R <input_dir> <output_dir> [comma-separated methods]
# Input CSVs have no header. Output: status, time, location, scatter and cell flags.
# Versions: R 4.3.3, cellWise 2.5.7, GSE 4.2-4.
suppressMessages({library(cellWise); library(GSE)})
args <- commandArgs(trailingOnly = TRUE)
in_dir <- args[1]; out_dir <- args[2]
methods <- if (length(args) >= 3) strsplit(args[3], ",")[[1]] else c("cellMCD", "cellMCD_a0.5", "DI", "TSGS")
dir.create(out_dir, showWarnings = FALSE, recursive = TRUE)
files <- list.files(in_dir, pattern = "\\.csv$", full.names = TRUE)

run_one <- function(X, method) {
  n <- nrow(X); p <- ncol(X)
  t0 <- proc.time()[["elapsed"]]
  res <- tryCatch({
    if (method %in% c("cellMCD", "cellMCD_a0.5")) {
      al <- if (method == "cellMCD") 0.75 else 0.5  # alpha=0.5 permits more contaminated or missing cells.
      a <- suppressWarnings(cellMCD(X, alpha = al, checkPars = list(coreOnly = TRUE)))
      fl <- (a$W == 0) & !is.na(X)
      list(mu = as.numeric(a$mu), S = a$S, flags = fl)
    } else if (method == "DI") {
      a <- suppressWarnings(DI(X, checkPars = list(coreOnly = TRUE)))
      fl <- matrix(FALSE, n, p); fl[a$indcells] <- TRUE; fl <- fl & !is.na(X)
      list(mu = as.numeric(a$center), S = a$cov, flags = fl)
    } else if (method == "TSGS") {
      a <- suppressWarnings(suppressMessages(TSGS(X)))
      list(mu = as.numeric(getLocation(a)), S = getScatter(a), flags = NULL)
    }
  }, error = function(e) e)
  dt <- proc.time()[["elapsed"]] - t0
  if (inherits(res, "error") || any(!is.finite(res$mu)) || any(!is.finite(res$S))) {
    return(c(0, dt, rep(NA, p + p * p + n * p)))
  }
  fl <- if (is.null(res$flags)) rep(NA, n * p) else as.numeric(res$flags)
  c(1, dt, res$mu, as.numeric(res$S), fl)
}

for (f in files) {
  X <- as.matrix(read.csv(f, header = FALSE, na.strings = "NA"))
  id <- sub("\\.csv$", "", basename(f))
  for (m in methods) {
    set.seed(1)
    out <- run_one(X, m)
    write.table(out, file.path(out_dir, paste0(id, "__", m, ".csv")),
                row.names = FALSE, col.names = FALSE)
  }
}
