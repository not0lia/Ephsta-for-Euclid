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
void Three_parameter_solution(double t, double d, double r, double s, double, double, double t_f, double *pp);
void Six_parameter_solution(double *sol, double *s_tab, double *pp);
double *Im_reconstruction(double *params);


/************************************* ADAPTORS ********************************/

void writefits(DATA_TYPE *, char *, int , int );
DATA_TYPE *readfits(char *name, int *ww, int *hh);
void read_config(char *filename);
void Input_Preparation(double *tab, double indx0, double indx1, double indx2, double indx3, double indx4, double indx5, double indx6, double indx7);
void Init_vector(int w, int h, double *tab);
void Sub_Image_impair(double *im, int h,double x0, double y0, int w, double *subb_im);
void Sub_Image(double *im, int h,double x0, double y0, int w, double *subb_im);
void read_star_pos(double *x_s, double *y_s);
void Scale_table(double *s_tab,double theta_factor, double d_factor, double tfr_factor);
void read_im_prep(char *prepname);

/************************************* CENTRAL FUNCTIONS ********************************/


/* ***************** General Calculations ******************/

double Sum_of_array(double *val, int pt);
double Deg_to_Rad(double deg);
double Min_Max_Diff(double max, double min);
/* ***************** Source lens properties functions ******************/
void cg(double *im, int w, int h, double *cgx, double *cgy, double *tf_rad, double fit_radx, double fit_rady);
/*double TF(double *im, int w, int h);*/
double Calcule_distance(double x1,double y1, double x2, double y2);
void Param_equations(double cg0, double cg1 ,double phi0  , double theta , double d, double mu, double *star_par);
/* ***************** Parameter space step functions ******************/
double Steps_func(double min,double max,int nb);
double Simplex_factor(double s, double max, double min);
/* ***************** CHI2 functions ******************/
double Chi_square(double *obs, double *simu, int w, int h);
double Chi2_function(double *parms);
double Chi23sol_function(double *t_p);

int Fitting_constraints(double tfr_fit, double cgx_fit, double cgy_fit, double fstar2, double tf);

/* ***************** Minimisation functions ******************/
double amotry(double **p, double *y, double *psum, int ndim,
	double (*funk)(double *), int ihi, double fac);
void amoeba(double **p, double y[], int ndim, double ftol,
	double (*funk)(double []), int *nfunk);
/********************* Interpolation *************************/
void spline_allocate();
void Bspline(DATA_TYPE *,DATA_TYPE *,double, double);
void splie2(DATA_TYPE *,DATA_TYPE *,DATA_TYPE *,int ,int ,DATA_TYPE *);
void splin2(DATA_TYPE *,DATA_TYPE *,DATA_TYPE *,DATA_TYPE *,int,int ,DATA_TYPE *,DATA_TYPE *,DATA_TYPE *,DATA_TYPE *,DATA_TYPE *,DATA_TYPE *);
void spline(DATA_TYPE *,DATA_TYPE *,int,DATA_TYPE,DATA_TYPE,DATA_TYPE *,DATA_TYPE *);
void splint(DATA_TYPE *,DATA_TYPE *,DATA_TYPE *,int,DATA_TYPE ,DATA_TYPE *);

double linear_interpol(double xn, double yn, double *psf);
void interpolation_grid(double dx, double dy, double *res);
void shift_grid(double dx, double dy, double *shift);


/******************* Sampling functions *********************/
void oversampling(double *tab, double *o_tab, int s_factor, int width, int w2);
void resampling(double *tab, double *res_tab, int s_factor, int width, int w_res);


/*****************   PSF modelling functions ******************/
int PSF_candidate_critiria(double pix,double max_pix, double dist_max, double dist_min, double x0, double y0, double i, double j);

/***************** Background fit functions *******************/
void Extract_Backgrnd(double *im, int h);
void sort_func(double *tab, int h);
double median_func(double *tab, int h);
double weighted_median_func(double *tab, int n, double bin);
double mean_func(double *tab, int n);
double weight_mean_func(double *tab, int n, int e0);
void hist(double *im, double *histogram, double *val, double bin, int w, double max_val);
double standard_dev(double *im, int n, double mean);
double weight_standard_dev(double *im, int n, double mean, int e0);
double sigma_clip_mean(double *im,int w, double bin);
double sigma_clipping(double *im, int n, double bin, double max_val, int w);
double pre_clipping(double *im, int n, double bin, double max_val, int w);
void aperture_im(double *im, int w, int x0, int y0, int arad, int drad);
double Stellar_Prof_Str(double *sub, int w, int mesh);
void Stellar_profile(double *im, int w, int h, double x_s, double y_s,double *cgx, double *cgy, double *tf_rad);
void Aperture_Profile(double *im, int w, int h, int k);


void Image_Diff();




void Star_finder(double *im, int mesh, int w, int h, double *x_s, double *y_s, double *tf_s, int *k, int d_max, int d_min, double pix_min );
void Maxi_val(double *im, int mesh, double *param);
double Distance(int i, int j, int x_c, int y_c);

void eigenv_grid(int mesh, double *, double *);
double second_order(int mesh,  double *im);
void gauss_weight(int mesh, double *im, double *im2, int w, int xi, int yi, double *tab);
void Star_Extraction(double *im, int mesh, int w, int h);
void Star_construction_gauss(int w, int h, double x_s, double y_s, double *cgt, double *vec);

double Backgrnd(double *im, int w, int x0, int y0,double bin);





/* ***************** Image generation function ******************/
/* It will not be part of the code later */
double* definition_image(int width, int height, double x1, double y1, double x2, double y2, double sigma_1, double sigma_2, double A1, double A2,double background);
double* definition_large_image(int width, int height );
double *test_image();


/* ***************** PSF definition functions ******************/
double definition_gaussian(double x0, double y0,  int i, int j, double g_total, double sigma);
double norm_gaussian(int width, int height,double x0, double y0, double sigma);
double polynomial(int i, int j , double pow_1, double pow_2, double pow_3);
double* psf_table_func(int width, int height, double x0, double y0, double sigma, double A);




/*************************** TESTS ****************************/
void test_value_sumofvalue();
void test_value_degtorad();
void test_value_minmaxdiff();
void test_value_stepfunc();
void test_value_sortfunc();
void test_IputPreparation();
void test_ParamEquations();
void Create_im_test();
void test_SubImpairIm();
void test_SubPairIm();
void test_CGval();
void test_medianImpair();
void test_medianPair();
void test_median();
void test_mean();
void test_Extract_Backgrnd();
void test_chi2Val();
void test_im_bilinInterpol();
void test_testing_returns();
void testing_array_returns(double *tab);
void Create_im_shifting();
void test_shiftGrid();
void test_shiftGrid_pos();
void test_shiftGrid_neg();
void test_shiftGrid_posneg();
void test_shiftGrid_negpos();
void test_interpolShiftpPos();
void test_interpolShiftpPosNeg();
void test_interpolShiftpNegPos();
void test_interpolShiftpNeg();
void test_ImageReconstruction();
void test_StellarProf_stretson();

void test_finder_func(double *im,  int w, int h, double *clean);

void Im_construction_gauss_source_lens(double *parms, int w, int h, double sigma);
void Im_Gauss_PSF(double sigma);

void test_Gauss_PSF();
void test_ImageReconstruction_Gauss();
void Create_point_image();
void CG_test_images();


