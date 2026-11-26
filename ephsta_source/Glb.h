//double* Im_global ;
//int  width_global ;
//int   height_global ;

int sub_width_global;
int sub_height_global;
double* Sub_im_global;

double* Im_model_global;

double theta_fix;
double distance_fix;
double ratio_fix;

/* Interpolation */
double *psf;
double *psf2;
double *psf3;


char   im_file[256];
char   sol3_im_file[256];
char   final_im_file[256];
char   psf_file[256];
char   psf_file2[256];
char   sub_im_file[256];
char   res_file[256];
char   result_file[256];
char   chi2map_file[356];

int    h_s;
double xi0, yi0;

double theta_min, theta_max;
double distance_min, distance_max ;
double tf_ratio_min , tf_ratio_max ;

int    nb;
int psf_w;
int psf_w2;
double s_1, s_3;
double background;
double sky;
double gain;
double aper_rad;
double star_position_penalty;
double min_star_separation;
int no_zone_rad;
int d_min;
double pix_min;
double ron;

double cgx_psf;
double cgy_psf;
double tf_rad_psf;
double cgx_psf2;
double cgy_psf2;
double tf_rad_psf2;
double cgx;
double cgy;
double tf_rad;




