#include<stdio.h>
#include<math.h>
#include<stdlib.h>
#include<string.h>
#include<ctype.h>
#include<time.h>
#include<err.h>

#include "short.h"


/************************************* USE CASES ********************************/

void Im_reconstruction_psf(double *parms, double *model_tab, int prnt);
void Im_reconstruction_psf_3star(double *star_par, double *model_tab, int prnt);
void Im_reconstruction_psf_1star(double *star_par, double *model_tab, int prnt);
double Star_position_penalty(double dx, double dy);
double Physical_bounds_penalty(double distance, double ratio);
double Physical_bounds_penalty_3star(double d2, double mu2, double d3, double mu3);
double Minimum_separation_penalty(double d, double min_sep);
void Three_parameter_solution(double t, double d, double r, double s, double, double, double t_f, double *pp);
void Six_parameter_solution(double *sol, double *s_tab, double *pp);
void Ten_parameter_solution(double *sol, double *s, double *pp);
double *Im_reconstruction(double *params);


/************************************* ADAPTORS ********************************/

void writefits(DATA_TYPE *, char *, int , int );
DATA_TYPE *readfits(char *name, int *ww, int *hh);
void read_config(char *filename);
void Input_Preparation(double *tab, double indx0, double indx1, double indx2, double indx3, double indx4, double indx5, double indx6, double indx7);
void Sub_Image_impair(double *im, int h,double x0, double y0, int w, double *subb_im);
void Scale_table(double *s_tab,double s, double theta_factor, double d_factor, double tfr_factor);
/* ********************************** CENTRAL FUNCTIONS ********************************/


/* ***************** General Calculations ******************/

double Sum_of_array(double *val, int pt);
double Deg_to_Rad(double deg);
double Min_Max_Diff(double max, double min);
/* ***************** Source lens properties functions ******************/
void cg(double *im, int w, int h, double *cgx, double *cgy, double *tf_rad, double fit_radx, double fit_rady);
/*double TF(double *im, int w, int h);*/
void Param_equations(double cg0, double cg1 ,double phi0  , double theta , double d, double mu, double *star_par);
void Param_equations_3star(double cg0, double cg1, double phi0, double theta2, double d2, double mu2, double theta3, double d3, double mu3, double *star_par);
/* ***************** Parameter space step functions ******************/
double Steps_func(double min,double max,int nb);
double Simplex_factor(double s, double max, double min);
/* ***************** CHI2 functions ******************/
double Chi_square(double *obs, double *simu, int w, int h);
double Chi_square_sized(double *obs, double *model, int w, int h, double fit_radx, double fit_rady);

double Chi2_function_sized(double *parms);
double Chi2_function_sized_3star(double *parms);

double Chi23sol_function(double *t_p);

double One_star_fit_python(double *im_obs, int width, double *psff1, int psf_w, int h_s_arg, double background, double fit_radx, double fit_rady, double *model_tab, double *residual_tab);
void Residuals_2star_python(double *parms, double *im_obs, int width, double *psff1, double *psff2, int psf_w, int h_s_arg, double sky, double rad, double *residual_out);
void Residuals_3star_python(double *parms, double *im_obs, int width, double *psff1, double *psff2, double *psff3, int psf_w, int h_s_arg, double sky, double rad, double *residual_out);

int Fitting_constraints(double tfr_fit, double cgx_fit, double cgy_fit, double fstar2, double tf);
/* ***************** Minimisation functions ******************/
double amotry(double **p, double *y, double *psum, int ndim,
	double (*funk)(double *), int ihi, double fac);
void amoeba(double **p, double y[], int ndim, double ftol,
	double (*funk)(double []), int *nfunk);
/********************* Interpolation *************************/
void spline_allocate();
void spline_deallocate();
void Bspline(DATA_TYPE *,DATA_TYPE *,double, double);
void splie2(DATA_TYPE *,DATA_TYPE *,DATA_TYPE *,int ,int ,DATA_TYPE *);
void splin2(DATA_TYPE *,DATA_TYPE *,DATA_TYPE *,DATA_TYPE *,int,int ,DATA_TYPE *,DATA_TYPE *,DATA_TYPE *,DATA_TYPE *,DATA_TYPE *,DATA_TYPE *);
void spline(DATA_TYPE *,DATA_TYPE *,int,DATA_TYPE,DATA_TYPE,DATA_TYPE *,DATA_TYPE *);
void splint(DATA_TYPE *,DATA_TYPE *,DATA_TYPE *,int,DATA_TYPE ,DATA_TYPE *);



/******************* Sampling functions *********************/


/*****************   PSF modelling functions ******************/
int PSF_candidate_critiria(double pix,double max_pix, double dist_max, double dist_min, double x0, double y0, double i, double j);

/***************** Background fit functions *******************/













/* ***************** Image generation function ******************/
/* It will not be part of the code later */
double* definition_large_image(int width, int height );


/* ***************** PSF definition functions ******************/
