# ==============================================================================
# Bayesian Data Analysis Final Project
# Model: Hierarchical Beta Regression (Varying Intercepts & Varying Slopes)
# Data: TidyTuesday (2026-09-29) - health.csv
# ==============================================================================

# 1. Load Packages
required_pkgs <- c("tidyverse", "brms", "posterior", "bayesplot", "tidybayes", "loo")
missing_pkgs <- required_pkgs[!vapply(required_pkgs, requireNamespace, logical(1), quietly = TRUE)]
if (length(missing_pkgs) > 0) {
  stop("Please install the following required packages first: ", paste(missing_pkgs, collapse = ", "))
}

library(tidyverse)
library(brms)
library(posterior)
library(bayesplot)
library(tidybayes)
library(loo)

set.seed(2026)
# 2. Load & Clean Data
df_raw <- read_csv("health.csv", na = c("", "NA"), show_col_types = FALSE)

dat <- df_raw %>%
  filter(
    !is.na(HL_SHP_HOS_2025),
    !is.na(GC_UCA_KM2_2025),
    !is.na(GC_DEV_WIG_2025),
    !is.na(GC_DEV_USR_2025),
    GC_UCA_KM2_2025 > 0
  ) %>%
  mutate(
    log_area = log(GC_UCA_KM2_2025),
    log_area_z = as.numeric(scale(log_area)),
    income_grp = factor(
      GC_DEV_WIG_2025,
      levels = c("High income", "Upper Middle", "Lower Middle", "Low income")
    ),
    region_grp = factor(GC_DEV_USR_2025),
    country_grp = factor(GC_CNT_GAD_2025),
    y_prop_raw = HL_SHP_HOS_2025 / 100
  )

# Squeeze strictly into (0, 1) for standard Beta likelihood (Smithson & Verkuilen)
n_valid <- nrow(dat)
dat <- dat %>%
  mutate(
    y_prop = (y_prop_raw * (n_valid - 1) + 0.5) / n_valid
  ) %>%
  select(
    ID_UC_G0,
    city = GC_UCN_MAI_2025,
    country = country_grp,
    area_km2 = GC_UCA_KM2_2025,
    log_area_z,
    income_grp,
    region_grp,
    y_hos = HL_SHP_HOS_2025,
    y_prop
  )

cat("Valid rows:", nrow(dat), "| Number of regions:", n_distinct(dat$region_grp), "\n")
# 3. Priors & Prior Predictive Check (Scale 0-1)
priors_hier_beta <- c(
  prior(normal(-0.5, 1.5), class = "Intercept"),
  prior(normal(0, 1), class = "b"),
  prior(exponential(1), class = "sd"),
  prior(lkj(2), class = "cor"),
  prior(gamma(2, 0.1), class = "phi")
)
fit_prior_only <- brm(
  formula = bf(y_prop ~ log_area_z + income_grp + (1 + log_area_z | region_grp)),
  data = dat,
  family = Beta(),
  prior = priors_hier_beta,
  sample_prior = "only",
  backend = "cmdstanr",
  chains = 4,
  iter = 1500,
  warmup = 500,
  seed = 2026,
  refresh = 0
)

prior_pred_draws <- posterior_predict(fit_prior_only, ndraws = 100)
prior_pred_df <- map_dfr(seq_len(nrow(prior_pred_draws)), function(s) {
  tibble(draw = s, y_rep = prior_pred_draws[s, ])
})

p_prior <- ggplot() +
  geom_density(
    data = prior_pred_df,
    aes(x = y_rep, group = draw),
    color = "#6baed6",
    alpha = 0.25,
    linewidth = 0.4
  ) +
  geom_density(
    data = dat,
    aes(x = y_prop),
    color = "#111111",
    linewidth = 1.1
  ) +
  coord_cartesian(xlim = c(0, 1)) +
  labs(
    title = "Prior Predictive Check: Hospital Proximity Proportion",
    subtitle = "Blue lines: 100 prior predictive draws; Black line: observed HL_SHP_HOS_2025 / 100",
    x = "Proportion Within ~1 km of Hospital (0-1 scale)",
    y = "Density"
  ) +
  theme_minimal(base_size = 11)

print(p_prior)
ggsave("fig1_prior_predictive.png", p_prior, width = 7, height = 4.5, dpi = 300)
# 4. Fit Hierarchical Beta Varying-Slopes Model via Stan (NUTS)
fit_beta_slope <- brm(
  formula = bf(y_prop ~ log_area_z + income_grp + (1 + log_area_z | region_grp)),
  data = dat,
  family = Beta(),
  prior = priors_hier_beta,
  backend = "cmdstanr",
  chains = 4,
  iter = 2500,
  warmup = 1000,
  seed = 2026,
  control = list(adapt_delta = 0.95),
  save_pars = save_pars(all = TRUE),
  refresh = 0, cores = 4
)
saveRDS(fit_beta_slope, "fit_beta_slope.rds")

draws_all <- as_draws_array(fit_beta_slope)

diag_table <- summarise_draws(
  draws_all,
  "median",
  ~quantile(.x, probs = c(0.05, 0.95)),
  "rhat",
  "ess_bulk",
  "ess_tail"
)

key_params <- c(
  "b_Intercept", "b_log_area_z",
  paste0("b_income_grp", gsub(" ", "", levels(dat$income_grp)[-1])),
  "phi",
  "sd_region_grp__Intercept", "sd_region_grp__log_area_z",
  "cor_region_grp__Intercept__log_area_z"
)

print(diag_table %>% filter(variable %in% key_params), n = 20)
# 5. Posterior Predictive Check
ppc_draws <- posterior_predict(fit_beta_slope, ndraws = 100, seed = 2026)
ppc_df <- map_dfr(seq_len(nrow(ppc_draws)), function(i) {
  tibble(draw = i, y_rep = ppc_draws[i, ])
})

p_ppc <- ggplot() +
  geom_density(
    data = ppc_df,
    aes(x = y_rep, group = draw),
    color = "#6baed6",
    alpha = 0.25,
    linewidth = 0.4
  ) +
  geom_density(
    data = dat,
    aes(x = y_prop),
    color = "#111111",
    linewidth = 1.1
  ) +
  coord_cartesian(xlim = c(0, 1)) +
  labs(
    title = "Posterior Predictive Check: Density Overlay (Beta Model)",
    subtitle = "Blue lines: 100 posterior predictive draws; Black line: observed proportion",
    x = "Proportion Within ~1 km of Hospital (0-1 scale)",
    y = "Density"
  ) +
  theme_minimal(base_size = 11)

print(p_ppc)
ggsave("fig2_posterior_predictive.png", p_ppc, width = 7, height = 4.5, dpi = 300)
# 6. Posterior Results: Medians & 90% Credible Intervals
# A. Summary table for key parameters (median & 90% CrI)
results_table <- diag_table %>%
  filter(variable %in% key_params) %>%
  mutate(
    median_90ci = sprintf("%.2f (%.2f, %.2f)", median, `5%`, `95%`)
  ) %>%
  select(variable, median_90ci, rhat, ess_bulk, ess_tail)

print(results_table, n = 20)

# B. Region-specific slopes on logit scale (varying slopes = b_log_area_z + r_log_area_z[g])
post_df <- as_draws_df(draws_all)
reg_levels <- levels(dat$region_grp)
n_reg <- length(reg_levels)

region_slopes_df <- map_dfr(seq_len(n_reg), function(g) {
  reg_label <- reg_levels[g]
  col_name <- paste0("r_region_grp[", gsub(" ", ".", reg_label), ",log_area_z]")
  total_slp <- post_df$b_log_area_z + post_df[[col_name]]
  q_vals <- quantile(total_slp, probs = c(0.05, 0.50, 0.95))
  tibble(
    region = reg_label,
    q05 = q_vals[1],
    median = q_vals[2],
    q95 = q_vals[3],
    median_90ci = sprintf("%.2f (%.2f, %.2f)", q_vals[2], q_vals[1], q_vals[3])
  )
}) %>%
  arrange(median)

print(region_slopes_df, n = 15)

# C. Key results plot: Forest plot of varying slopes across regions
p_slopes <- ggplot(region_slopes_df, aes(x = median, y = reorder(region, median))) +
  geom_vline(xintercept = 0, linetype = "dashed", color = "gray50") +
  geom_errorbar(
    aes(xmin = q05, xmax = q95),
    orientation = "y",
    height = 0.22,
    color = "#2b5c8f",
    linewidth = 0.8
  ) +
  geom_point(size = 2.8, color = "#1b365d") +
  labs(
    title = "Region-Specific Slope of Urban Area Size on Hospital Proximity",
    subtitle = "Posterior medians with 90% credible intervals on logit scale (per 1 SD log area)",
    x = "Slope of Standardized Log Urban Area (logit units)",
    y = "World Region"
  ) +
  theme_minimal(base_size = 11)

print(p_slopes)
ggsave("fig3_varying_slopes.png", p_slopes, width = 7.5, height = 4.5, dpi = 300)
# Optional PSIS-LOO diagnostic
loo_res <- loo(fit_beta_slope)
print(loo_res)

# Save summary objects for Quarto report rendering
saveRDS(
  list(
    n_obs = nrow(dat),
    n_regions = n_reg,
    results_table = results_table,
    region_slopes_df = region_slopes_df,
    loo = loo_res
  ),
  file = "bda_results.rds"
)

# 7. Session Info
# ---- Extra checks (not in team script): verify numbers quoted in the report ----
cat("\n==== EXTRA CHECKS ====\n")
cat("Parameter names for income:\n"); print(grep("^b_income", variables(fit_beta_slope), value = TRUE))
cat("\nIncome contrasts (median, 90% CrI):\n")
print(diag_table %>% filter(grepl("^b_income", variable)))
cat("\nDivergences / treedepth:\n")
np <- nuts_params(fit_beta_slope)
print(np %>% group_by(Parameter) %>% summarise(sum = sum(Value), max = max(Value)) %>% filter(Parameter %in% c("divergent__","treedepth__")))
cat("\nPrior predictive: share < 0.01:", mean(prior_pred_draws < 0.01), " share > 0.99:", mean(prior_pred_draws > 0.99), "\n")
cat("PPC: observed mean/sd/q05:", mean(dat$y_prop), sd(dat$y_prop), quantile(dat$y_prop, .05), "\n")
cat("PPC: median replicated mean/sd/q05:", median(apply(ppc_draws,1,mean)), median(apply(ppc_draws,1,sd)), median(apply(ppc_draws,1,quantile,.05)), "\n")
cat("Pareto k: max =", max(loo_res$diagnostics$pareto_k), " n>0.5 =", sum(loo_res$diagnostics$pareto_k > 0.5), " n>0.7 =", sum(loo_res$diagnostics$pareto_k > 0.7), "\n")
cat("Countries:", n_distinct(dat$country), "\n")
print(table(dat$region_grp)); print(table(dat$income_grp))
sessionInfo()
