/*
 * nelder_mead.c -- downhill-simplex minimisation for EPHSTA.
 *
 * Written for EPHSTA from the published description of the method:
 *   J. A. Nelder & R. Mead, The Computer Journal 7, 308 (1965), with the standard
 *   coefficients and the outside/inside contraction steps of
 *   J. C. Lagarias, J. A. Reeds, M. H. Wright & P. E. Wright, SIAM J. Optim. 9, 112 (1998).
 *
 * It replaces amoeba.c and amotry.c and keeps the calling convention of the rest of the code:
 *
 *   void amoeba(double **p, double y[], int ndim, double ftol,
 *               double (*funk)(double []), int *nfunk);
 *
 *   p    : simplex, ndim+1 vertices p[1..ndim+1][1..ndim] (1-based, as allocated by the callers)
 *   y    : function values at the vertices, y[1..ndim+1], computed by the caller beforehand
 *   ftol : stop when 2|f_worst - f_best| / (|f_worst| + |f_best| + TINY) < ftol
 *   funk : function of a 1-based vector x[1..ndim]
 *   nfunk: number of function evaluations done here
 *
 * On return every vertex and value is updated and the best vertex is in p[1], y[1].
 * If MAX_EVAL evaluations are reached the routine prints a warning and returns the current
 * simplex (it does not stop the program).
 */
#include <stdio.h>
#include <stdlib.h>
#include <math.h>

#define MAX_EVAL 5000000
#define TINY 1.0e-20

/* coefficients: reflection, expansion, contraction, shrink */
static const double NM_ALPHA = 1.0, NM_GAMMA = 2.0, NM_BETA = 0.5, NM_SIGMA = 0.5;

/* x[1..n] = c[1..n] + t * (d[1..n] - c[1..n]) */
static void nm_line(double *x, const double *c, const double *d, double t, int n)
{
    int k;
    for (k = 1; k <= n; k++) x[k] = c[k] + t * (d[k] - c[k]);
}

static void nm_replace(double **p, double *y, int v, const double *x, double fx, int n)
{
    int k;
    for (k = 1; k <= n; k++) p[v][k] = x[k];
    y[v] = fx;
}

void amoeba(double **p, double y[], int ndim, double ftol,
            double (*funk)(double []), int *nfunk)
{
    const int nv = ndim + 1;
    int v, k, best, worst, second;
    double *cen = (double *)malloc((ndim + 1) * sizeof(double));
    double *xr  = (double *)malloc((ndim + 1) * sizeof(double));
    double *xt  = (double *)malloc((ndim + 1) * sizeof(double));
    double fr, ft, spread;

    *nfunk = 0;
    for (;;) {
        /* best, worst and second-worst vertices */
        best = worst = 1;
        for (v = 2; v <= nv; v++) {
            if (y[v] < y[best]) best = v;
            if (y[v] > y[worst]) worst = v;
        }
        second = (worst == 1) ? 2 : 1;
        for (v = 1; v <= nv; v++)
            if (v != worst && y[v] > y[second]) second = v;

        spread = 2.0 * fabs(y[worst] - y[best]) / (fabs(y[worst]) + fabs(y[best]) + TINY);
        if (spread < ftol) break;
        if (*nfunk >= MAX_EVAL) {
            printf("amoeba: %d function evaluations reached, returning the current simplex\n", MAX_EVAL);
            break;
        }

        /* centroid of all vertices except the worst */
        for (k = 1; k <= ndim; k++) {
            double s = 0.0;
            for (v = 1; v <= nv; v++) if (v != worst) s += p[v][k];
            cen[k] = s / ndim;
        }

        /* reflection of the worst vertex through the centroid */
        nm_line(xr, cen, p[worst], -NM_ALPHA, ndim);
        fr = funk(xr); (*nfunk)++;

        if (fr < y[best]) {
            /* expansion further along the same direction */
            nm_line(xt, cen, xr, NM_GAMMA, ndim);
            ft = funk(xt); (*nfunk)++;
            if (ft < fr) nm_replace(p, y, worst, xt, ft, ndim);
            else         nm_replace(p, y, worst, xr, fr, ndim);
            continue;
        }
        if (fr < y[second]) {                       /* accept the reflection */
            nm_replace(p, y, worst, xr, fr, ndim);
            continue;
        }
        if (fr < y[worst]) {                        /* outside contraction */
            nm_line(xt, cen, xr, NM_BETA, ndim);
            ft = funk(xt); (*nfunk)++;
            if (ft <= fr) { nm_replace(p, y, worst, xt, ft, ndim); continue; }
        } else {                                    /* inside contraction */
            nm_line(xt, cen, p[worst], NM_BETA, ndim);
            ft = funk(xt); (*nfunk)++;
            if (ft < y[worst]) { nm_replace(p, y, worst, xt, ft, ndim); continue; }
        }

        /* shrink every vertex towards the best one */
        for (v = 1; v <= nv; v++) {
            if (v == best) continue;
            nm_line(xt, p[best], p[v], NM_SIGMA, ndim);
            nm_replace(p, y, v, xt, funk(xt), ndim);
            (*nfunk)++;
        }
    }

    /* best vertex first, as the callers expect */
    best = 1;
    for (v = 2; v <= nv; v++) if (y[v] < y[best]) best = v;
    if (best != 1) {
        double tmp = y[1]; y[1] = y[best]; y[best] = tmp;
        for (k = 1; k <= ndim; k++) { tmp = p[1][k]; p[1][k] = p[best][k]; p[best][k] = tmp; }
    }
    free(cen); free(xr); free(xt);
}
