# R reference for formula fits on data with missing values (na.action = na.omit).
# Reads { columns: { name: [values with null] }, newdata: {...} } on stdin.
suppressPackageStartupMessages(library(jsonlite))
fixture <- fromJSON(file("stdin"), simplifyVector = FALSE)
as_column <- function(values) {
  if (all(vapply(values, function(v) is.null(v) || is.character(v), logical(1))) &&
      any(vapply(values, is.character, logical(1)))) {
    return(vapply(values, function(v) if (is.null(v)) NA_character_ else v, character(1)))
  }
  vapply(values, function(v) if (is.null(v)) NA_real_ else as.numeric(v), numeric(1))
}
frame <- function(columns) as.data.frame(lapply(columns, as_column), stringsAsFactors = FALSE)
df <- frame(fixture$columns)
newdata <- frame(fixture$newdata)

glm_result <- function(model) {
  list(
    coefficients = unname(coef(model)),
    nobs = nobs(model),
    deviance = deviance(model),
    residuals = unname(residuals(model, type = "response")),
    fitted = unname(fitted(model)),
    omitted = unname(as.integer(model$na.action)) - 1L,
    predicted = unname(predict(model, newdata = newdata, type = "response"))
  )
}

out <- list(
  gaussian = glm_result(glm(y ~ x + z, data = df, family = gaussian())),
  binomial = glm_result(glm(b ~ x, data = df, family = binomial())),
  transform = suppressWarnings(glm_result(glm(y ~ log(w) + x, data = df, family = gaussian()))),
  weighted = glm_result(glm(y ~ x, data = df, family = gaussian(), weights = wt))
)

if (requireNamespace("lme4", quietly = TRUE)) {
  suppressPackageStartupMessages(library(lme4))
  mixed <- lmer(y ~ x + (1 | g), data = df, REML = FALSE)
  out$lmer <- list(
    fixed = unname(fixef(mixed)),
    nobs = nobs(mixed),
    omitted = unname(as.integer(attr(model.frame(mixed), "na.action"))) - 1L
  )
}

cat(toJSON(out, digits = NA, auto_unbox = TRUE, na = "null"))
