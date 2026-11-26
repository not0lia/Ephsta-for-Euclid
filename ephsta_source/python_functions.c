extern int psf_wh;

#include "types.h"
#include "Glb.h"

/*
 * One_star_fit_python : ctypes-callable wrapper for the 1-star PSF fit.
 * Self-contained: takes the observed cutout and PSF directly as arguments
 * (does not require main.c's setup / Sub_im_global to be pre-populated),
 * matching the style of Chi2_function_python.
 *
 * Arguments:
 *   im_obs   : observed cutout, width*width doubles
 *   width    : cutout width (and height; assumed square)
 *   psff1    : PSF stamp, psf_w*psf_w doubles
 *   psf_w    : PSF stamp width (and height; assumed square)
 *   h_s_arg  : half-size of the cutout (cutout width should be 2*h_s_arg+1)
 *   background : fixed sky/background level to use in the model
 *   fit_radx, fit_rady : aperture radius for both the cg() centroid/flux
 *              measurement and the chi2 sum
 *   model_tab, residual_tab : pre-allocated output arrays (width*width
 *              doubles each), filled with the model and (obs - model)
 *
 * Returns: chi2 (double)
 */
double One_star_fit_python(double *im_obs, int width, double *psff1, int psf_w,
                            int h_s_arg, double background, double fit_radx, double fit_rady,
                            double *model_tab, double *residual_tab)
{
    int i;
    double chi2 = 0.;
    double star_par[4];
    double local_cgx = 0., local_cgy = 0., local_tf = 0.;

    psf_wh = psf_w;
    h_s = h_s_arg;
    sub_width_global = width;
    psf = psff1;

    cg(im_obs, width, width, &local_cgx, &local_cgy, &local_tf, fit_radx, fit_rady);

    star_par[0] = local_cgx;
    star_par[1] = local_cgy;
    star_par[2] = local_tf;
    star_par[3] = background;

    Im_reconstruction_psf_1star(star_par, model_tab, 1);

    chi2 = Chi_square_sized(model_tab, im_obs, width, width, fit_radx, fit_rady);
    chi2 += star_position_penalty;

    for(i=0;i<width*width;i++){
        residual_tab[i] = im_obs[i] - model_tab[i];
    }

    printf("One_star_fit_python : chi2 = %f cgx = %f cgy = %f tf = %f background = %f \n",
           chi2, local_cgx, local_cgy, local_tf, background);

    return chi2;
}


/*
 * Residuals_2star_python : per-pixel weighted residual vector for the
 * 2-star model, for use with scipy.optimize.least_squares (TRF).
 * Self-contained, mirroring Chi2_function_sized_python's style.
 *
 * Unlike Chi2_function_sized_python (which returns a scalar chi2, for
 * amoeba/MCMC), this returns one residual per pixel:
 *   residual[i] = (obs[i]*gain - model[i]*gain) / sqrt(var[i])
 * for pixels inside the fitting aperture, and 0 for pixels outside it --
 * exactly mirroring Chi_square_sized's own per-pixel formula and
 * aperture mask, so that sum(residual**2) == Chi_square_sized's chi2
 * exactly. least_squares minimizes 0.5*sum(fun(x)**2) by default, so
 * this residual vector is directly compatible with a proper,
 * gain/read-noise-weighted least-squares fit.
 *
 * Arguments (0-indexed parms, 6 elements): [xcg, ycg, tf, theta, distance, ratio]
 *   im_obs, width : observed cutout
 *   psff1, psff2 : PSF stamps for star1, star2
 *   psf_w, h_s_arg : PSF stamp width, cutout half-size
 *   sky, rad : fixed sky level, aperture radius
 *   residual_out : pre-allocated output array, width*width doubles
 *
 * Returns: void (fills residual_out)
 */
void Residuals_2star_python(double *parms, double *im_obs, int width,
                             double *psff1, double *psff2, int psf_w, int h_s_arg,
                             double sky, double rad, double *residual_out)
{
    double *im_model;
    double star_par[7];
    
    double var, x, y;
    int i, j;

    im_model = (double *)malloc(width*width*sizeof(double));

    psf_wh = psf_w;
    h_s = h_s_arg;
    sub_width_global = width;
    psf = psff1;
    psf2 = psff2;

    Param_equations(parms[0], parms[1], parms[2], parms[3], parms[4], parms[5], star_par);
    star_par[6] = sky;

    Im_reconstruction_psf(star_par, im_model, 0);

    for(i=0; i<width*width; i++) residual_out[i] = 0.;

    for(i=0; i<width; i++)
        for(j=0; j<width; j++)
        {
            x = (double)(i - width/2);
            y = (double)(j - width/2);
            if (pow(x*x/(rad*rad) + y*y/(rad*rad), 1./2) < 1)
            {
                var = im_obs[i + width*j]*gain + ron*ron;  /* matches Chi_square_sized's convention of computing variance from the observed flux */
                if (var < 1.) var = 1.;
                residual_out[i + width*j] = (im_obs[i + width*j]*gain - im_model[i + width*j]*gain) / sqrt(var);
            }
        }

    free(im_model);

    return;
}


/*
 * Residuals_3star_python : same as Residuals_2star_python, but for the
 * 3-star model. See that function's docstring for the general design.
 *
 * Arguments (0-indexed parms, 9 elements):
 *   [xcg, ycg, tf, theta2, d2, mu2, theta3, d3, mu3]
 *   psff1, psff2, psff3 : PSF stamps for star1, star2, star3
 *   (remaining arguments match Residuals_2star_python)
 */
void Residuals_3star_python(double *parms, double *im_obs, int width,
                             double *psff1, double *psff2, double *psff3,
                             int psf_w, int h_s_arg, double sky, double rad,
                             double *residual_out)
{
    double *im_model;
    double star_par[10];
    
    double var, x, y;
    int i, j;

    im_model = (double *)malloc(width*width*sizeof(double));

    psf_wh = psf_w;
    h_s = h_s_arg;
    sub_width_global = width;
    psf = psff1;
    psf2 = psff2;
    psf3 = psff3;

    Param_equations_3star(parms[0], parms[1], parms[2],
                           parms[3], parms[4], parms[5],
                           parms[6], parms[7], parms[8],
                           star_par);
    star_par[9] = sky;

    Im_reconstruction_psf_3star(star_par, im_model, 0);

    for(i=0; i<width*width; i++) residual_out[i] = 0.;

    for(i=0; i<width; i++)
        for(j=0; j<width; j++)
        {
            x = (double)(i - width/2);
            y = (double)(j - width/2);
            if (pow(x*x/(rad*rad) + y*y/(rad*rad), 1./2) < 1)
            {
                var = im_obs[i + width*j]*gain + ron*ron;  /* matches Chi_square_sized's convention of computing variance from the observed flux */
                if (var < 1.) var = 1.;
                residual_out[i + width*j] = (im_obs[i + width*j]*gain - im_model[i + width*j]*gain) / sqrt(var);
            }
        }

    free(im_model);

    return;
}




