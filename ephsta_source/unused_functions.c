/*
 * unused_functions.c
 *
 * Functions that are not called by main.c, by the notebooks or by the
 * Python modules (trf_fitting, mcmc_fitting, initial_guess_3star,
 * model_comparison). They were moved here unchanged, out of
 * python_functions.c and Image_reconstruction.c (NoSky_solution).
 *
 * This file is NOT in the makefile, so it is not compiled and these
 * functions are not part of ephsta or libephsta.so. Their prototypes are
 * no longer in types.h; they are declared just below instead. To use them
 * again, add unused_functions.c to SRCS in the makefile.
 */

extern int psf_wh;

#include "types.h"
#include "Glb.h"

void NoSky_solution(double *sol, double *s, double *pp);
void NoSky_solution_python(double *tab, double *s,double *sol, double sky,char *conf_file);
void Impair_Cutout(double *im, int w ,int h, int h_s);
void Residual(double *obs, double *model, double *res, int w, int h);
double Chi2_function_sized_python(double *parms, double *im_obs, int width,
                                  double *psff1, double *psff2, int psf_w, int h_s, double sky, double rad);
double Chi2_function_python(double *parms, double *im_obs, int width, double *psff1, double *psff2, int psf_w, int h_s);
double Chi2_function_sized_3star_python(double *parms, double *im_obs, int width, double *psff1, double *psff2, double *psff3, int psf_w, int h_s_arg, double sky, double rad);
double Single_Star_Function_python(double *parms, double *im_obs, int width, double *psff, int psf_w, int h_s);
void Residuals_python(double *parms, double *res,double *im_model, char *conf_file);
void Single_Star_Par(double *im_obs, int w, int h, double fit_radx, double fit_rady, double *tab);
void Bspline_Interpolation(double *im, int w, int h, double dx, double dy);
void Test_writefits(int w);


/*
 * Local_star_position_penalty : same smooth out-of-bounds penalty as
 * Star_position_penalty (Image_reconstruction.c), but takes psf_w/h_s as
 * explicit arguments instead of reading the globals, since some of the
 * Python-facing wrappers below take psf_w/h_s as local parameters that
 * can shadow (and potentially disagree with) the global values.
 */
static double Local_star_position_penalty(double dx, double dy, int psf_w_local, int h_s_local)
{
    double limit, excess_x, excess_y;
    double penalty_scale = 1.0e10;

    limit = (double)(psf_w_local/2 - h_s_local);
    if (limit < 1.) limit = 1.;

    excess_x = fabs(dx) - limit;
    excess_y = fabs(dy) - limit;
    if (excess_x < 0.) excess_x = 0.;
    if (excess_y < 0.) excess_y = 0.;

    return penalty_scale * (excess_x*excess_x + excess_y*excess_y);
}


double Chi2_function_python_1(double *parms, char *conf_file)
{
    

    char   config_file[256];
    double chi2 = 0.;
    DATA_TYPE *im_model, *psff1, *psff2, *Sub_im_obs;
    int ndim = 8;
    double tab[ndim];
    double star_par[ndim-1];
    int  width, height, psf_w, psf_w2, psf_h, psf_h2;
    
    // ======================================== //
    int i, j;

    DATA_TYPE *vec1, *vec2;

    //FILE *par;

    // ======================================== //
    
    sprintf(config_file,"%s", conf_file );
    printf("config_file = %s \n",config_file);
    read_config(config_file);
    printf("im_file = %s \n",sub_im_file);
    Sub_im_obs = readfits(sub_im_file,&width,&height);
     
    psff1 = readfits(psf_file,&psf_w,&psf_h);
    psff2 = readfits(psf_file2,&psf_w2,&psf_h2);
    psf_wh = psf_w;
    // ======================================== //
    vec1 =(DATA_TYPE *)malloc(psf_wh*psf_wh*sizeof(DATA_TYPE));
    vec2 =(DATA_TYPE *)malloc(psf_wh*psf_wh*sizeof(DATA_TYPE));
    // ======================================== //
    
    im_model = (DATA_TYPE *)malloc(width*width*sizeof(DATA_TYPE));

    Input_Preparation(tab, 0.0,parms[0],parms[1], parms[2], parms[3], parms[4], parms[5], parms[6]);
    Param_equations(tab[1], tab[2],tab[3], tab[4], tab[5], tab[6], star_par);
    star_par[6] = tab[7];
    
    //Im_reconstruction_python(star_par,im_model,1);
    /**************** PSF  construction or model ****************/
    // Initialisation of the star vectors
    for(i=0;i<psf_wh*psf_wh;i++){vec1[i] = 0.;}
    for(i=0;i<psf_wh*psf_wh;i++){vec2[i] = 0.;}


    spline_allocate();
    Bspline(psff1,vec1,-star_par[0], -star_par[1]);
    Bspline(psff2,vec2,-star_par[2], -star_par[3]);
    
    printf("x1 = %f y1 = %f x2 = %f y2 = %f f1 = %f f2 = %f \n", star_par[0]+ sub_width_global/2,
        star_par[1]+ width/2 ,star_par[2]+ width/2, star_par[3]+ width/2
   , star_par[4], star_par[5]);
    
    for(i=0;i<2*h_s+1;i++)
    {
            for(j=0;j<2*h_s+1;j++)
            {
                im_model[i + width*j] = star_par[4]* vec1[i +psf_wh/2 - h_s + psf_wh*(j+psf_wh/2 - h_s)]
                        +  star_par[5] * vec2[i +psf_wh/2 - h_s+ psf_wh*(j+psf_wh/2 - h_s)] + star_par[6];

             }
     }
    
    chi2 = Chi_square( im_model,  Sub_im_obs, width, width);
    chi2 += Star_position_penalty(-star_par[0], -star_par[1])
          + Star_position_penalty(-star_par[2], -star_par[3]);
    
    free(vec1);
    free(vec2);
    free(im_model);
    free(Sub_im_obs);
    //free(psff2);
    //free(psff1);
    spline_deallocate();
    return chi2;
}


double Chi2_function_python(double *parms, double *im_obs, int width,
                            double *psff1, double *psff2, int psf_w, int h_s)
{
    

    //char   config_file[256];
    double chi2 = 0.;
    DATA_TYPE *im_model, *vec1, *vec2;
    int ndim = 8;
    double tab[ndim];
    double star_par[ndim-1];
    
    
    // ======================================== //
    int i, j;

    
    // ======================================== //
    vec1 =(DATA_TYPE *)malloc(psf_w*psf_w*sizeof(DATA_TYPE));
    vec2 =(DATA_TYPE *)malloc(psf_w*psf_w*sizeof(DATA_TYPE));
    im_model = (DATA_TYPE *)malloc(width*width*sizeof(DATA_TYPE));
    // ======================================== //
    
    
    
    Input_Preparation(tab, 0.0,parms[0],parms[1], parms[2], parms[3], parms[4], parms[5], parms[6]);
    Param_equations(tab[1], tab[2],tab[3], tab[4], tab[5], tab[6], star_par);
    star_par[6] = tab[7];
    printf("tab[1] = %f, tab[2]= %f,tab[3]= %f, tab[4]= %f, tab[5]= %f, tab[6]= %f \n",tab[1], tab[2],tab[3], tab[4], tab[5], tab[6]);
    
    //Im_reconstruction_python(star_par,im_model,1);
    /**************** PSF  construction or model ****************/
    // Initialisation of the star vectors
    for(i=0;i<psf_w*psf_w;i++){vec1[i] = 0.;}
    for(i=0;i<psf_w*psf_w;i++){vec2[i] = 0.;}
    //printf("psf_w = %d \n", psf_w);
    //printf("h_s = %d \n", h_s);
    psf_wh = psf_w;
    printf("star_par[0] = %f \n",star_par[0]);

    spline_allocate();
    Bspline(psff1,vec1,-star_par[0], -star_par[1]);
    Bspline(psff2,vec2,-star_par[2], -star_par[3]);
    //writefits(psff2,"psf_2_test.fits",psf_w,psf_w);
    //printf("x1 = %f y1 = %f x2 = %f y2 = %f f1 = %f f2 = %f \n", star_par[0]+
    //       width/2,
    //star_par[1]+ width/2 ,star_par[2]+ width/2, star_par[3]+ width/2
   //, star_par[4], star_par[5]);
    
    for(i=0;i<2*h_s+1;i++)
    {
            for(j=0;j<2*h_s+1;j++)
            {
                im_model[i + width*j] = star_par[4]* vec1[i +psf_w/2 - h_s + psf_w*(j+psf_w/2 - h_s)]
                        +  star_par[5] * vec2[i +psf_w/2 - h_s+ psf_w*(j+psf_w/2 - h_s)] + star_par[6];

             }
     }
    
    chi2 = Chi_square( im_model,  im_obs, width, width);
    chi2 += Star_position_penalty(-star_par[0], -star_par[1])
          + Star_position_penalty(-star_par[2], -star_par[3]);
    //writefits(im_model,"dao_test.fits",width,width);  // debug output, disabled: don't write a file on every likelihood call
    
    free(vec1);
    free(vec2);
    free(im_model);
    spline_deallocate();
    return chi2;
}


double Single_Star_Function_python(double *parms, double *im_obs, int width,
                            double *psff, int psf_w, int h_s)
{
    
    double chi2 = 0.;
    DATA_TYPE *im_model, *vec;
    
    // ======================================== //
    int i, j;
    
    // ======================================== //
    vec =(DATA_TYPE *)malloc(psf_w*psf_w*sizeof(DATA_TYPE));
    im_model = (DATA_TYPE *)malloc(width*width*sizeof(DATA_TYPE));
    // ======================================== //
    
    


    /**************** PSF  construction or model ****************/
    // Initialisation of the star vectors
    for(i=0;i<psf_w*psf_w;i++){vec[i] = 0.;}
    psf_wh = psf_w;
   

    spline_allocate();
    Bspline(psff,vec,-parms[0], -parms[1]);

    for(i=0;i<2*h_s+1;i++)
    {
            for(j=0;j<2*h_s+1;j++)
            {
                im_model[i + width*j] = parms[2]* vec[i +psf_w/2 - h_s + psf_w*(j+psf_w/2 - h_s)] + parms[3];} }
    
    chi2 = Chi_square( im_model,  im_obs, width, width);
    
    free(vec);
    free(im_model);
    spline_deallocate();
    return chi2;
}


void Single_Star_Par(double *im_obs, int w, int h, double fit_radx, double fit_rady, double *res)
{
    double cgx=0., cgy=0., tf_rad=0., t_f=0.;
    cg(im_obs, w, h, &cgx, &cgy, &tf_rad, 2*fit_radx, 2*fit_rady);
    t_f = Sum_of_array(im_obs, w*h);
    
    res[0] = cgx; res[1] = cgy; res[2] = tf_rad;; res[3] = t_f;
    
    return;
}


void Bspline_Interpolation(double *im, int w, int h, double dx, double dy)
{
    DATA_TYPE *vec;
    int i =0;
    
    vec =(DATA_TYPE *)malloc(w*h*sizeof(DATA_TYPE));
    for(i=0;i<w*h;i++){vec[i] = 0.;}
    
    psf_wh = w;
    spline_allocate();
    Bspline(im,vec,dx, dy);
     
    writefits(vec,"test_341_inter.fits",w,h);
     
    spline_deallocate();
    free(vec);
    
    return;
}


void Impair_Cutout(double *im, int w, int h, int hh)
{
    double *sub_im;
    int n = (2*hh+1)*(2*hh+1);
    sub_im=(double *)malloc(n*sizeof(double));
    printf("2*hh+1 = %d \n",2*hh+1 );
    printf("w = %d \n",w);
    Sub_Image_impair(im, hh,w/2,h/2,w,sub_im);
    
    writefits(sub_im,"sub_im_test.fits",2*hh+1,2*hh+1);
    printf("sub_im done \n");
    
    free(sub_im);
    
    return;
}


void Test_writefits(int w)
{
    double *tab = malloc(w*w*sizeof(double));
    int i = 0;
    
    for(i=0;i<w*w;i++){tab[i]=3.;}
    //for(i=0;i<w*w;i++){tab[i]=im[i];}
    
    writefits(tab, "writefits_test.fits", w, w);
    
    free(tab);
    return; 
}


double Chi2_function_sized_python(double *parms, double *im_obs, int width,
                                  double *psff1, double *psff2, int psf_w, int h_s, double sky, double rad)
{
    DATA_TYPE *im_model, *vec1, *vec2;
    int ndim = 8, i, j;
    double tab[ndim];
    double star_par[ndim-1];
    double chi2 = 0.;
    
    // ======================================== //
    vec1 =(DATA_TYPE *)malloc(psf_w*psf_w*sizeof(DATA_TYPE));
    vec2 =(DATA_TYPE *)malloc(psf_w*psf_w*sizeof(DATA_TYPE));
    im_model = (DATA_TYPE *)malloc(width*width*sizeof(DATA_TYPE));
    // ======================================== //
    
    background = sky;
    printf("background = %f \n", background);
    
    Input_Preparation(tab, 0.0,parms[0], parms[1], parms[2], background, parms[3], parms[4], parms[5] );
    Param_equations(tab[1], tab[2],tab[3], tab[4], tab[5], tab[6], star_par);
    star_par[6] = tab[7];
    
    // Initialisation of the star vectors
    for(i=0;i<psf_w*psf_w;i++){vec1[i] = 0.;}
    for(i=0;i<psf_w*psf_w;i++){vec2[i] = 0.;}
    printf("psf_w = %d \n", psf_w);
    printf("h_s = %d \n", h_s);
    psf_wh = psf_w;
    
    spline_allocate();
    Bspline(psff1,vec1,-star_par[0], -star_par[1]);
    Bspline(psff2,vec2,-star_par[2], -star_par[3]);
    //writefits(psff2,"psf_2_test.fits",psf_w,psf_w);
    printf("x1 = %f y1 = %f x2 = %f y2 = %f f1 = %f f2 = %f \n", star_par[0]+
           width/2,
        star_par[1]+ width/2 ,star_par[2]+ width/2, star_par[3]+ width/2
   , star_par[4], star_par[5]);
    
    for(i=0;i<2*h_s+1;i++)
    {
            for(j=0;j<2*h_s+1;j++)
            {
                im_model[i + width*j] = star_par[4]* vec1[i +psf_w/2 - h_s + psf_w*(j+psf_w/2 - h_s)]
                        +  star_par[5] * vec2[i +psf_w/2 - h_s+ psf_w*(j+psf_w/2 - h_s)] + star_par[6];

             }
     }
    
    chi2 = Chi_square_sized(im_model,  im_obs, width, width, rad, rad);
    chi2 += Local_star_position_penalty(-star_par[0], -star_par[1], psf_w, h_s)
          + Local_star_position_penalty(-star_par[2], -star_par[3], psf_w, h_s);
    
    free(vec1);
    free(vec2);
    free(im_model);
    spline_deallocate();
    return chi2;
    
}


void Residuals_python(double *parms, double *res, double *im_model, char *conf_file)
{
    

    char   config_file[256];
    //double *im_model;
    
    int ndim = 8;
    double tab[ndim];
    double star_par[ndim-1];
    //double res[ww*ww];
    
    
    //printf("ww = %d \n", ww);
    sprintf(config_file,"%s", conf_file );
    //printf("config_file = %s \n",config_file);
    read_config(config_file);
    //printf("im_file = %s \n",im_file);
    Sub_im_global = readfits(sub_im_file,&sub_width_global,&sub_width_global);
     
    psf = readfits(psf_file,&psf_wh,&psf_wh);
    psf2 = readfits(psf_file2,&psf_wh,&psf_wh);
     
    
    
    //im_model = (double *)malloc(sub_width_global*sub_width_global*sizeof(double));

    Input_Preparation(tab, 0.0,parms[0],parms[1], parms[2], parms[3], parms[4], parms[5], parms[6]);
    Param_equations(tab[1], tab[2],tab[3], tab[4], tab[5], tab[6], star_par);
    star_par[6] = tab[7];
    printf("par1 = %f , par2 = %f , par 3 = %f par4 = %f, par5 = %f par6 = %f par7 = %f \n",star_par[0],star_par[1], star_par[2],star_par[3], star_par[4], star_par[5], star_par[6]);
    //printf("sub_width = %d, psf_w = %d h_s = %d \n",sub_width_global, psf_wh, h_s );
    Im_reconstruction_psf(star_par,im_model,1);
    //writefits(im_model,"im_model.fits",sub_width_global,sub_width_global);
    
    Residual( im_model,  Sub_im_global, res, sub_width_global, sub_width_global);
    

    //free(im_model);
    return ;
}


void Residual(double *obs, double *model, double *res, int w, int h)
{

    int i=0 , j=0, n = w*h;
    double gain = 3.48, ron= 3.245;
    double var[n];
    
    ron = ron/gain;
    for(i=0;i<n;i++){
        var[i] = model[i]/gain + ron*ron;
        if(var[i]<1.) var[i] = 1.;
    }

    for(i=0;i<w;i++) for(j=0;j<h;j++) res[i + w*j] = (model[i + w*j] - obs[i + w*j])/(pow(var[i+w*j],0.5 ));

    return;

}


void NoSky_solution_python(double *tab, double *s,double *sol, double sky, char *conf_file)
{
    
    char   config_file[256];
    int i = 0;
    background = sky;
    printf("background = %f \n", background);
    
    sprintf(config_file,"%s", conf_file );
    //printf("config_file = %s \n",config_file);
    read_config(config_file);
    Sub_im_global = readfits(sub_im_file,&sub_width_global,&sub_width_global);
    psf = readfits(psf_file,&psf_wh,&psf_wh);
    psf2 = readfits(psf_file2,&psf_wh,&psf_wh);
    
    NoSky_solution(tab, s, sol);
    for(i=0;i<7;i++) printf("sol = %f \n", sol[i]);
    
    return;
}


/*
 * Chi2_function_sized_3star_python : ctypes-callable chi2 evaluation for
 * the 3-star model, for use in Python-side local refinement (scipy
 * least_squares) or MCMC (emcee), mirroring Chi2_function_sized_python's
 * role but for 3 stars. Self-contained: sets the globals needed by
 * Im_reconstruction_psf_3star (psf_wh, h_s, sub_width_global, psf, psf2,
 * psf3) from the arguments given, rather than requiring main.c's setup.
 *
 * Arguments:
 *   parms (0-indexed, 9 elements): [xcg, ycg, tf, theta2, d2, mu2, theta3, d3, mu3]
 *   im_obs, width : observed cutout
 *   psff1, psff2, psff3 : PSF stamps for star1, star2, star3
 *   psf_w, h_s_arg : PSF stamp width, cutout half-size
 *   sky : fixed sky/background level
 *   rad : aperture radius for the chi2 sum (fit_radx = fit_rady = rad)
 *
 * Returns: chi2 (double)
 */
double Chi2_function_sized_3star_python(double *parms, double *im_obs, int width,
                                         double *psff1, double *psff2, double *psff3,
                                         int psf_w, int h_s_arg, double sky, double rad)
{
    double *im_model;
    double star_par[10];
    double chi2 = 0.;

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

    chi2 = Chi_square_sized(im_model, im_obs, width, width, rad, rad);
    chi2 += star_position_penalty;
    chi2 += Physical_bounds_penalty_3star(parms[4], parms[5], parms[7], parms[8]);

    free(im_model);

    return chi2;
}


void NoSky_solution(double *sol, double *s, double *pp)
{
    int i, j;
    double chi_2_min = 10000000.;
    int ndim = 6, ndim2 = 0, ndim22 = 0 ;

    double **p;
    double *yy;
    double ftol = 0.00001;
    int nfunk=0.;
    //double tab_im_simu[sub_width_global*sub_width_global];


    ndim2=ndim+1; ndim22=ndim+2;

    yy=(double *)malloc(ndim22*sizeof(double));
    if(yy==NULL)
          {
             err(-1,"%s:%d malloc(%lu) failed",__FILE__,__LINE__,ndim22*sizeof(double*));
          }

    p=(double **)malloc(ndim22*sizeof(double *));
    for(i=1;i<=ndim2;i++) p[i]=(double *)malloc(ndim2*sizeof(double));

    for(i=0;i<ndim;i++) for(j=0;j<ndim2;j++) p[j+1][i+1]=sol[i+1];
    //for(i=0;i<ndim;i++) printf("sol = %f \n", sol[i+1]);
    for(i=0;i<ndim;i++) p[i+2][i+1] += s[i];
    
    for(i=0;i<ndim;i++) for(j=0;j<ndim2;j++) printf(" AFTER pij = %f\n",p[j+1][i+1] );
    for(i=1;i<=ndim+1;i++)  {
                            yy[i]=Chi2_function_sized(p[i]);
                        }

    amoeba(p,yy,ndim,ftol,Chi2_function_sized,&nfunk);
    printf("nfunk = %d \n", nfunk);


    for(i=1;i<=ndim2;i++) {
                        printf("yy after amoeba : %f \n", yy[i]);
                        if (yy[i] < chi_2_min){
                           chi_2_min = yy[i];
                           //printf("yy_i = %f \n",yy[i] );
                            pp[0] =yy[i]; pp[1] =p[i][1]; pp[2] =p[i][2]; pp[3] =p[i][3];
                            pp[4] =p[i][4]; pp[5] =p[i][5]; pp[6] =p[i][6];
                           /*Input_Preparation(pp,yy[i],p[i][1],p[i][2], p[i][3], p[i][4], p[i][5], p[i][6] );*/
                            //printf("chi22 = %f \n", chi_2_min);
                                                    }
                                }
    
    for(i=1;i<=ndim+1;i++)  { free(p[i]);}
    free(p);
    free(yy);


    return;
}
