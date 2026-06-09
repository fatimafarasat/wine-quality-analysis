# =============================================================================
# Wine Quality Analysis -- Statistical Learning (AMI22T) Home Exercise 1
# =============================================================================
# -----------------------------------------------------------------------------
# 0. SETUP -- install and load all required packages
# -----------------------------------------------------------------------------

cat("Step 0: setting up packages...\n")

required_packages <- c(
  "MASS",      # lda(), qda()
  "class",     # knn()
  "splines",   # ns() -- natural cubic splines (built-in, no install needed)
  "boot",      # cross-validation helper
  "pROC",      # roc(), auc() for ROC curves
  "caret",     # createFolds() for stratified cross-validation
  "car",       # vif() for variance inflation factors
  "corrplot"   # heatmap-style correlation plot
)

# Install any package that isn't already installed
for (pkg in required_packages) {
  if (!requireNamespace(pkg, quietly = TRUE)) {
    cat("  installing", pkg, "...\n")
    install.packages(pkg, repos = "https://cloud.r-project.org")
  }
}

# Load the packages we will use
suppressPackageStartupMessages({
  library(MASS)
  library(class)
  library(splines)
  library(pROC)
  library(caret)
  library(car)
  library(corrplot)
})

set.seed(42)   # makes results reproducible

cat("Setup complete.\n\n")


# -----------------------------------------------------------------------------
# 1. DATA LOADING AND PREPARATION
# -----------------------------------------------------------------------------

cat("Step 1: loading data...\n")

# Read the two CSV files (semicolon-separated)
red   <- read.csv("winequality-red.csv",   sep = ";", check.names = FALSE)
white <- read.csv("winequality-white.csv", sep = ";", check.names = FALSE)

cat("  Red wines:  ", nrow(red),   "\n")
cat("  White wines:", nrow(white), "\n")

# Add wine type and combine
red$type   <- "red"
white$type <- "white"
wine <- rbind(red, white)

# Add type_red as 0/1 dummy variable
wine$type_red <- as.integer(wine$type == "red")

# Convert column names to syntactically valid R names (e.g., "fixed acidity" -> "fixed.acidity")
names(wine) <- make.names(names(wine))

cat("  Combined:   ", nrow(wine), "wines\n")
cat("  Missing values:", sum(is.na(wine)), "\n")
cat("  Duplicate rows:", sum(duplicated(wine[, 1:12])), "\n\n")


# -----------------------------------------------------------------------------
# 2. EXPLORATORY DATA ANALYSIS
# -----------------------------------------------------------------------------

cat("Step 2: exploratory data analysis...\n")

# Distribution of the response variable
cat("\nQuality distribution:\n")
print(table(wine$quality))

cat("\nMean quality by type:\n")
print(aggregate(quality ~ type, data = wine, FUN = mean))

# Correlation matrix
predictors_all <- c("fixed.acidity", "volatile.acidity", "citric.acid",
                    "residual.sugar", "chlorides", "free.sulfur.dioxide",
                    "total.sulfur.dioxide", "density", "pH", "sulphates",
                    "alcohol", "type_red")

corr_mat <- cor(wine[, c(predictors_all, "quality")])

cat("\nCorrelations with quality (sorted by absolute value):\n")
qcor <- sort(abs(corr_mat[, "quality"]), decreasing = TRUE)
print(round(corr_mat[names(qcor), "quality"], 3))

# Plot the correlation heatmap (Figure 1 left in the report)
corrplot(corr_mat,
         method = "color",
         type   = "full",
         addCoef.col = "black",
         tl.col = "black",
         tl.cex = 0.7,
         number.cex = 0.55,
         col = colorRampPalette(c("steelblue", "white", "firebrick"))(200),
         title = "Correlation matrix (all variables)",
         mar   = c(0, 0, 1.5, 0))

cat("\n  -> Correlation heatmap drawn (Plots panel)\n\n")


# -----------------------------------------------------------------------------
# 3. PART 2: LINEAR REGRESSION WITH DIAGNOSTICS
# -----------------------------------------------------------------------------

cat("Step 3: full linear regression (M0)...\n")

# Fit the full model
fit_M0 <- lm(quality ~ ., data = wine[, c(predictors_all, "quality")])

cat("\n=== M0: Full multiple linear regression ===\n")
print(summary(fit_M0))

cat("\nVariance inflation factors (VIF > 10 = collinearity concern):\n")
print(round(sort(vif(fit_M0), decreasing = TRUE), 2))

# Diagnostic plots (the standard 4-panel plot from base R)
par(mfrow = c(2, 2))
plot(fit_M0, which = 1:4)
par(mfrow = c(1, 1))
cat("\n  -> Diagnostic plots drawn (Plots panel)\n")

# Heteroscedasticity check
het_test <- lm(I(residuals(fit_M0)^2) ~ fitted(fit_M0))
cat("\nHeteroscedasticity slope test:\n")
print(summary(het_test)$coefficients)


# -----------------------------------------------------------------------------
# 4. PART 2 (EXTENSION): NON-LINEAR EFFECTS WITH NATURAL CUBIC SPLINES
# -----------------------------------------------------------------------------

cat("\nStep 4: non-linear extension (M1, M2)...\n")

# M1: replace alcohol with a natural spline
fit_M1 <- lm(quality ~ fixed.acidity + volatile.acidity + citric.acid +
               residual.sugar + chlorides + free.sulfur.dioxide +
               total.sulfur.dioxide + density + pH + sulphates +
               ns(alcohol, df = 4) + type_red,
             data = wine)

# M2: replace BOTH alcohol AND volatile acidity with natural splines
fit_M2 <- lm(quality ~ fixed.acidity + ns(volatile.acidity, df = 4) +
               citric.acid + residual.sugar + chlorides +
               free.sulfur.dioxide + total.sulfur.dioxide + density +
               pH + sulphates + ns(alcohol, df = 4) + type_red,
             data = wine)

cat("\n=== Model comparison ===\n")
comp <- data.frame(
  Model  = c("M0  Linear",
             "M1  + ns(alcohol, 4)",
             "M2  + ns(alc, 4) + ns(va, 4)"),
  Params = c(length(coef(fit_M0)), length(coef(fit_M1)), length(coef(fit_M2))),
  R2     = sapply(list(fit_M0, fit_M1, fit_M2), function(f) summary(f)$r.squared),
  AdjR2  = sapply(list(fit_M0, fit_M1, fit_M2), function(f) summary(f)$adj.r.squared),
  AIC    = sapply(list(fit_M0, fit_M1, fit_M2), AIC)
)
print(comp, row.names = FALSE)

# Partial F-tests to confirm the spline terms add real signal
cat("\nPartial F-tests:\n")
cat("\nM0 vs M1 (does ns(alcohol) help?):\n")
print(anova(fit_M0, fit_M1))
cat("\nM1 vs M2 (does ns(volatile acidity) help?):\n")
print(anova(fit_M1, fit_M2))
cat("\nM0 vs M2 (joint test):\n")
print(anova(fit_M0, fit_M2))


# -----------------------------------------------------------------------------
# 5. PART 3: BINARY CLASSIFICATION
# -----------------------------------------------------------------------------

cat("\nStep 5: binary classification...\n")

# Define the binary response: high quality if quality >= 7
wine$high_quality <- as.integer(wine$quality >= 7)

cat("\nClass balance for high_quality:\n")
print(prop.table(table(wine$high_quality)))

# Stratified 70/30 train/test split
pos <- which(wine$high_quality == 1)
neg <- which(wine$high_quality == 0)
train_idx <- c(sample(pos, round(0.7 * length(pos))),
               sample(neg, round(0.7 * length(neg))))
train <- wine[train_idx, ]
test  <- wine[-train_idx, ]

# Standardise predictors using TRAINING statistics 
xform <- function(x_train, x_test) {
  mu    <- colMeans(x_train)
  sigma <- apply(x_train, 2, sd)
  list(tr = scale(x_train, center = mu, scale = sigma),
       te = scale(x_test,  center = mu, scale = sigma))
}
sc   <- xform(train[, predictors_all], test[, predictors_all])
X_tr <- sc$tr
X_te <- sc$te
y_tr <- train$high_quality
y_te <- test$high_quality

# Choose K for KNN by 10-fold CV with the 1-SE rule
cat("\nTuning K for KNN (this takes a moment)...\n")
k_grid <- 1:30
folds  <- caret::createFolds(factor(y_tr), k = 10, returnTrain = FALSE)
cv_acc <- matrix(NA, nrow = length(k_grid), ncol = length(folds))

for (j in seq_along(folds)) {
  hold <- folds[[j]]
  for (i in seq_along(k_grid)) {
    pred <- class::knn(train = X_tr[-hold, ],
                       test  = X_tr[hold,  ],
                       cl    = y_tr[-hold],
                       k     = k_grid[i])
    cv_acc[i, j] <- mean(pred == y_tr[hold])
  }
}

mean_acc  <- rowMeans(cv_acc)
sd_acc    <- apply(cv_acc, 1, sd)
best_idx  <- which.max(mean_acc)
threshold <- mean_acc[best_idx] - sd_acc[best_idx]
k_1se     <- max(k_grid[mean_acc >= threshold])

cat("KNN: best K by mean accuracy =", k_grid[best_idx],
    "; K chosen by 1-SE rule =", k_1se, "\n")

# Fit four classifiers on the training set
train_for_glm <- data.frame(X_tr, high_quality = y_tr)
test_for_glm  <- data.frame(X_te)

fit_log <- glm(high_quality ~ ., data = train_for_glm, family = binomial)
fit_lda <- lda(high_quality ~ ., data = train_for_glm)
fit_qda <- qda(high_quality ~ ., data = train_for_glm)
pred_knn <- class::knn(train = X_tr, test = X_te,
                       cl = y_tr, k = k_1se, prob = TRUE)

# Predicted probabilities for class = 1 from each classifier
prob_log <- predict(fit_log, newdata = test_for_glm, type = "response")
prob_lda <- predict(fit_lda, newdata = test_for_glm)$posterior[, "1"]
prob_qda <- predict(fit_qda, newdata = test_for_glm)$posterior[, "1"]
prob_knn <- ifelse(as.character(pred_knn) == "1",
                   attr(pred_knn, "prob"),
                   1 - attr(pred_knn, "prob"))

# Summary of test-set performance at threshold 0.5
metrics <- function(prob, y) {
  yhat <- as.integer(prob >= 0.5)
  cm <- table(actual = factor(y,    levels = c(0, 1)),
              pred   = factor(yhat, levels = c(0, 1)))
  TP <- cm[2, 2]; TN <- cm[1, 1]; FP <- cm[1, 2]; FN <- cm[2, 1]
  list(cm   = cm,
       Acc  = (TP + TN) / sum(cm),
       Sens = TP / (TP + FN),
       Spec = TN / (TN + FP),
       Prec = TP / (TP + FP),
       F1   = 2 * TP / (2 * TP + FP + FN),
       AUC  = as.numeric(pROC::auc(pROC::roc(y, prob, quiet = TRUE))))
}

res <- list(Logistic = metrics(prob_log, y_te),
            LDA      = metrics(prob_lda, y_te),
            QDA      = metrics(prob_qda, y_te),
            KNN      = metrics(prob_knn, y_te))

cat("\n=== Test-set performance (threshold = 0.5) ===\n")
summary_tab <- do.call(rbind, lapply(res, function(r)
  c(Accuracy    = r$Acc,
    Sensitivity = r$Sens,
    Specificity = r$Spec,
    Precision   = r$Prec,
    F1          = r$F1,
    AUC         = r$AUC)))
print(round(summary_tab, 4))

cat("\n=== Confusion matrices ===\n")
for (nm in names(res)) {
  cat("\n", nm, ":\n", sep = "")
  print(res[[nm]]$cm)
}

# ROC curves
roc_log <- pROC::roc(y_te, prob_log, quiet = TRUE)
roc_lda <- pROC::roc(y_te, prob_lda, quiet = TRUE)
roc_qda <- pROC::roc(y_te, prob_qda, quiet = TRUE)
roc_knn <- pROC::roc(y_te, prob_knn, quiet = TRUE)

plot(roc_log, col = "steelblue", main = "ROC curves: held-out test set",
     xlab = "False Positive Rate (1 - Specificity)",
     ylab = "True Positive Rate (Sensitivity)")
plot(roc_lda, col = "darkorange",  add = TRUE)
plot(roc_qda, col = "forestgreen", add = TRUE)
plot(roc_knn, col = "firebrick",   add = TRUE)
legend("bottomright",
       legend = sprintf("%-9s AUC=%.3f",
                        c("Logistic", "LDA", "QDA",
                          paste0("KNN(K=", k_1se, ")")),
                        c(roc_log$auc, roc_lda$auc, roc_qda$auc, roc_knn$auc)),
       col = c("steelblue", "darkorange", "forestgreen", "firebrick"),
       lwd = 2, bty = "n")
cat("\n  -> ROC plot drawn (Plots panel)\n")


# -----------------------------------------------------------------------------
# 6. PART 4: 10-FOLD CROSS-VALIDATION
# -----------------------------------------------------------------------------

cat("\nStep 6: 10-fold cross-validation (this takes a couple of minutes)...\n")

# --- Regression: M0 vs M2 via 10-fold CV ---
folds_reg <- caret::createFolds(seq_len(nrow(wine)), k = 10, returnTrain = FALSE)
mse_M0 <- numeric(10)
mse_M2 <- numeric(10)

for (j in seq_along(folds_reg)) {
  hold <- folds_reg[[j]]
  tr_w <- wine[-hold, ]
  te_w <- wine[hold,  ]

  m0 <- lm(quality ~ fixed.acidity + volatile.acidity + citric.acid +
             residual.sugar + chlorides + free.sulfur.dioxide +
             total.sulfur.dioxide + density + pH + sulphates +
             alcohol + type_red, data = tr_w)
  mse_M0[j] <- mean((te_w$quality - predict(m0, newdata = te_w))^2)

  m2 <- lm(quality ~ fixed.acidity + ns(volatile.acidity, df = 4) +
             citric.acid + residual.sugar + chlorides +
             free.sulfur.dioxide + total.sulfur.dioxide + density +
             pH + sulphates + ns(alcohol, df = 4) + type_red, data = tr_w)
  mse_M2[j] <- mean((te_w$quality - predict(m2, newdata = te_w))^2)
}

cat("\n=== Regression CV (10-fold MSE) ===\n")
cat(sprintf("M0 (linear): mean = %.4f, sd = %.4f\n", mean(mse_M0), sd(mse_M0)))
cat(sprintf("M2 (splines): mean = %.4f, sd = %.4f\n", mean(mse_M2), sd(mse_M2)))

cat("\nPaired t-test (per-fold MSE differences, M0 - M2):\n")
print(t.test(mse_M0, mse_M2, paired = TRUE))

# --- Classification CV with K re-tuned in each outer fold (nested CV) ---
cat("\nClassification 10-fold CV (with nested K tuning for KNN)...\n")

folds_cls <- caret::createFolds(factor(wine$high_quality), k = 10, returnTrain = FALSE)
cv_acc_cls <- matrix(NA, nrow = 4, ncol = 10,
                     dimnames = list(c("Logistic", "LDA", "QDA", "KNN"), NULL))
ks_chosen <- integer(10)

for (j in seq_along(folds_cls)) {
  hold <- folds_cls[[j]]
  tr   <- wine[-hold, ]
  te   <- wine[hold,  ]
  sc_j <- xform(tr[, predictors_all], te[, predictors_all])
  Xtr  <- sc_j$tr
  Xte  <- sc_j$te
  ytr  <- tr$high_quality
  yte  <- te$high_quality

  # Inner 5-fold CV to pick K (1-SE rule), to avoid biased evaluation
  inner_folds <- caret::createFolds(factor(ytr), k = 5, returnTrain = FALSE)
  inner_acc <- matrix(NA, length(k_grid), 5)
  for (jj in seq_along(inner_folds)) {
    h2 <- inner_folds[[jj]]
    for (ii in seq_along(k_grid)) {
      p <- class::knn(Xtr[-h2, ], Xtr[h2, ], ytr[-h2], k = k_grid[ii])
      inner_acc[ii, jj] <- mean(p == ytr[h2])
    }
  }
  mu_k <- rowMeans(inner_acc)
  sd_k <- apply(inner_acc, 1, sd)
  bi   <- which.max(mu_k)
  thr  <- mu_k[bi] - sd_k[bi]
  ks_chosen[j] <- max(k_grid[mu_k >= thr])

  # Fit and evaluate each classifier on this outer fold
  d_tr <- data.frame(Xtr, high_quality = ytr)
  d_te <- data.frame(Xte)

  yhat_log <- as.integer(predict(glm(high_quality ~ ., data = d_tr, family = binomial),
                                 newdata = d_te, type = "response") >= 0.5)
  yhat_lda <- predict(lda(high_quality ~ ., data = d_tr), newdata = d_te)$class
  yhat_qda <- predict(qda(high_quality ~ ., data = d_tr), newdata = d_te)$class
  yhat_knn <- class::knn(Xtr, Xte, ytr, k = ks_chosen[j])

  cv_acc_cls["Logistic", j] <- mean(yhat_log == yte)
  cv_acc_cls["LDA",      j] <- mean(yhat_lda == yte)
  cv_acc_cls["QDA",      j] <- mean(yhat_qda == yte)
  cv_acc_cls["KNN",      j] <- mean(yhat_knn == yte)

  cat(".")
}
cat(" done\n")

cat("\n=== Classification CV accuracy (10-fold) ===\n")
cv_summary <- data.frame(
  Mean = round(rowMeans(cv_acc_cls), 4),
  SD   = round(apply(cv_acc_cls, 1, sd), 4)
)
print(cv_summary)
cat("\nK chosen across folds (1-SE rule):", ks_chosen, "\n")

cat("\n=============================================================\n")
cat("Analysis complete.\n")
cat("the figures: heatmap, diagnostics, and ROC curves.\n")
cat("=============================================================\n")

# =============================================================================
# End of script
# =============================================================================

