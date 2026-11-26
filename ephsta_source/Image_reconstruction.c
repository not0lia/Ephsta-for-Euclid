extern int psf_wh;
//extern int aper_rad;
#include "Glb.h"
#include "types.h"

double gain = 3.48;
double ron  = 3.245;



///////////////////////////////////////////////////////////////////////////////////////////////////////////////////
///////////////////////////////////////////////////////////////////////////////////////////////////////////////////
//////////////////////////////////////////////// UNIT FUNCTIONS ///////////////////////////////////////////////////
///////////////////////////////////////////////////////////////////////////////////////////////////////////////////
///////////////////////////////////////////////////////////////////////////////////////////////////////////////////





void Param_equations(double cg0, double cg1 ,double phi0  , double theta , double d, double mu, double *star_par)
{
	double delta1= 0., delta2= 0.;
	double xi1= 0., yi1= 0., xi2= 0., yi2= 0.;   /* source-lens pixel coordinates */
	double phi1= 0., phi2= 0.;           /* source and lens total flux */



	/*
	 * Since mu <1/2 star1 will be the bright star and star2 is the faint star.
	 */
	delta1 = mu*d;
	delta2 = (1.0-mu)*d;
    //printf("cg0 = %f, cg1 =%f, phi0 =%f, theta=%f, d=%f, mu =%f \n", cg0, cg1, phi0, theta, d, mu);
	/* Degrees to radians for the cos and sin functions */
	theta = Deg_to_Rad(theta);
	/* Position of source and lens in cg coordinate starting from 0,0 point
	 * The photocenter is between the bright and faint star, so the bright star
	 * will be at the left and the faint at the right from the photocenter
	 * mu = Fstar2/(Fstar1 + Fstar2)*/

	xi1 =  -delta1*cos(theta) + cg0 ;
	yi1 =  -delta1*sin(theta)+ cg1 ;
	/************************************************************************/
	xi2 =  delta2*cos(theta) + cg0;
	yi2 =  delta2*sin(theta) + cg1;
	/* Flux of source and lens */
	phi1 = phi0*(1.0 - mu);
	phi2 = phi0*mu;

    /* Definition of the source and lens parameters table */
	star_par[0] = xi1;
	star_par[1] = yi1;
	star_par[2] = xi2;
	star_par[3] = yi2;
	star_par[4] = phi1;
	star_par[5] = phi2;

	return;
}

/*
 * Param_equations_3star : Generalizes Param_equations to a 3-star system.
 * Star1 is the reference (brightest) star; star2 and star3 are each
 * described by their own separation and orientation relative to star1,
 * (d2,theta2) and (d3,theta3), rather than a single shared axis through
 * the photocenter -- this is the natural generalization once there are
 * more than 2 stars, since 3 stars need not be collinear.
 *
 * Star1's own position is not free: it is solved from the requirement
 * that the flux-weighted centroid of all 3 stars sits exactly at the
 * photocenter (cg0,cg1), the same constraint that places star1 and star2
 * in the 2-star case.
 *
 * Arguments:
 *   cg0, cg1 : photocenter position (same meaning as in Param_equations)
 *   phi0     : total flux, F1+F2+F3
 *   theta2, d2, mu2 : orientation (deg), separation, and flux fraction
 *                     (F2/phi0) of star2 relative to star1
 *   theta3, d3, mu3 : same, for star3 relative to star1
 *   star_par : output array, filled with
 *              [x1,y1,x2,y2,x3,y3,phi1,phi2,phi3] (9 elements)
 *
 * Note: mu2+mu3 must be < 1 (star1 must retain positive flux); this is
 * not checked here, matching Param_equations' convention of leaving
 * bounds enforcement to the caller (see Physical_bounds_penalty).
 */
void Param_equations_3star(double cg0, double cg1, double phi0,
                            double theta2, double d2, double mu2,
                            double theta3, double d3, double mu3,
                            double *star_par)
{
	double x1_rel = 0., y1_rel = 0.;
	double xi1 = 0., yi1 = 0., xi2 = 0., yi2 = 0., xi3 = 0., yi3 = 0.;
	double phi1 = 0., phi2 = 0., phi3 = 0.;
	double theta2_rad, theta3_rad;

	theta2_rad = Deg_to_Rad(theta2);
	theta3_rad = Deg_to_Rad(theta3);

	/* star1's position relative to the photocenter, from the
	 * flux-weighted centroid constraint F1*x1+F2*x2+F3*x3 = 0 (and same
	 * for y), with x2 = x1 + d2*cos(theta2), x3 = x1 + d3*cos(theta3) */
	x1_rel = -(mu2*d2*cos(theta2_rad) + mu3*d3*cos(theta3_rad));
	y1_rel = -(mu2*d2*sin(theta2_rad) + mu3*d3*sin(theta3_rad));

	xi1 = x1_rel + cg0;
	yi1 = y1_rel + cg1;

	xi2 = x1_rel + d2*cos(theta2_rad) + cg0;
	yi2 = y1_rel + d2*sin(theta2_rad) + cg1;

	xi3 = x1_rel + d3*cos(theta3_rad) + cg0;
	yi3 = y1_rel + d3*sin(theta3_rad) + cg1;

	phi1 = phi0*(1.0 - mu2 - mu3);
	phi2 = phi0*mu2;
	phi3 = phi0*mu3;

	star_par[0] = xi1;
	star_par[1] = yi1;
	star_par[2] = xi2;
	star_par[3] = yi2;
	star_par[4] = xi3;
	star_par[5] = yi3;
	star_par[6] = phi1;
	star_par[7] = phi2;
	star_par[8] = phi3;

	return;
}

/*
 * Function that calculates the chi2 value between the observed and the model frame.
 * In a realistic world, the chi2 value should be equal to the degrees of freedom.
 * dof = N  - fit_parameters, if I understand this correctly, so for exemple, if we
 * have an image array of 15x15= 225 elements the dof = 225-6 = 219.
 *
 * In general from what I gather from internet and Andrew's statistics book, chi2 is
 * calculated as the sum of the (obs - model)**2/(standard deviation)**2. Apparently
 * this can be assumed to be equal to the expected value but not in our case. Why?
 *
 * we need to weight the elements, because they don't have all the same importance.
 * So we know that the difference between observation and model has to be divided by
 * the standard deviation**2 which is equal to the variace, which is equal to 1/weight.
 *  Now, we know that the variance is the sum of the (X- mean)**2/(n-1) and according
 *  to sextractor manual, the background can be equal to the image mean value if the
 *  frame is not very crowded. Then we should also divide this by the sqrt(gain) and
 *  not just the gain. See my calculations in my not for actual mathematical details.
 *
 *  Arguments: 1. the observed image pointer 2. the fitted image pointer 3,4. the
 *  width and height of the pointers
 *
 *  Returns: the chi2 value (double)
 */

double Chi_square(double *obs, double *model, int w, int h)
{


    double chi_2= 0.;
    int n= w*h, i=0 , j=0;
    double vall[n], var[n];
    
    
    
    for(i=0;i<n;i++){
        var[i] = model[i]*gain + ron*ron;
        if(var[i]<1.) var[i] = 1.;
    }
    /*if(fit_radx>w/2){printf("You are off the grid, choose smaller fitting radius \n");}
    else{
    
    for(i=0;i<w*w;i++)vall[i]=0.;
    
    for(i=0;i<w;i++)
             for(j=0;j<h;j++)
            {
                 
                 x = (double)(i-w/2);
                 y = (double)(j-h/2);

                 if (pow(x*x/(fit_radx*fit_radx) + y*y/(fit_rady*fit_rady),1./2 ) < 1)
                 {
                     vall[i + w*j] = pow(obs[i + w*j]*gain - model[i + w*j]*gain,2)/(var[i+ w*j]);
                     
                 }
            } }
    for(i=0;i<w;i++) for(j=0;j<h;j++) vall[i + w*j] = pow(model[i + w*j] - obs[i + w*j],2)/((obs[i+w*j] )/(gain));*/
    for(i=0;i<w;i++) for(j=0;j<h;j++) vall[i + w*j] = pow(obs[i + w*j]*gain - model[i + w*j]*gain,2)/(var[i+ w*j]);
	chi_2 = Sum_of_array(vall, n);
    
    return chi_2;

}


double Chi_square_sized(double *obs, double *model, int w, int h, double fit_radx,
                        double fit_rady)
{


    double chi_2= 0.;
    int n= w*h, i=0 , j=0;
    double vall[n], var[n];
    double x,y;
    //double fit_radx = 5., fit_rady = 5.;
    
    
    for(i=0;i<n;i++){
        var[i] = model[i]*gain + ron*ron;
        if(var[i]<1.) var[i] = 1.;
    }

    if(fit_radx > w/2.){
        printf("Warning: fit_radx (%.2f) exceeds half the cutout width (%.2f); clipping.\n", fit_radx, w/2.);
        fit_radx = w/2.;
    }
    if(fit_rady > h/2.){
        printf("Warning: fit_rady (%.2f) exceeds half the cutout height (%.2f); clipping.\n", fit_rady, h/2.);
        fit_rady = h/2.;
    }

    for(i=0;i<w*w;i++)vall[i]=0.;

    for(i=0;i<w;i++)
             for(j=0;j<h;j++)
            {
                 
                 x = (double)(i-w/2);
                 y = (double)(j-h/2);

                 if (pow(x*x/(fit_radx*fit_radx) + y*y/(fit_rady*fit_rady),1./2 ) < 1)
                 {
                     vall[i + w*j] = pow(obs[i + w*j]*gain - model[i + w*j]*gain,2)/(var[i+ w*j]);
                     
                 }
            }
    /*for(i=0;i<w;i++) for(j=0;j<h;j++) vall[i + w*j] = pow(model[i + w*j] - obs[i + w*j],2)/((obs[i+w*j] )/(gain));
    for(i=0;i<w;i++) for(j=0;j<h;j++) vall[i + w*j] = pow(obs[i + w*j]*gain - model[i + w*j]*gain,2)/(var[i+ w*j]);*/
    chi_2 = Sum_of_array(vall, n);
    
    return chi_2;

}




/*
 * Funtion that calculates the sum of all the values of an array.
 * Arguments : 1. the array (double pointer) 2. the length of the array (int)
 * Returns : a double that contains the value of the sum of all the indexes of the array
 */

double Sum_of_array(double *val, int pt)
{
	double value=0;
	int i;
	for(i=0;i<pt;i++) value +=  val[i];

	return value;
}



/*
 * Function that creates a sub frame of an image (bitmap), the frame will have an impair value of width and height.
 * The code receives the central coordinate and creates a box of w/2-1 , h/2 -1 size around the central coordinate given.
 *
 * Arguments : 1. the pointer of the image frame 2,3. the image width and height 4. the half size ( w/2-1 ) of the box
 * 5,6. the x0, y0 central coordinates in the image 7. the sub frame that is empty and will be filled in
 * the function (call by reference)
 *
 * Returns: void, the sub_im is called by reference
 *
 * Attention! If the width and height of the bitmap exceed the limits of the original frame then the function
 * uses pixels from the other side of the frame, producing wrong bitmap at the end. TO FIX
 */

void Sub_Image_impair(double *im, int h,double x0, double y0, int w, double *subb_im)
{

	int i,j;
	int width, height;
	double pix ;

	width = 2*h+1;
	height = 2*h+1;
	//ni = width*height;
	for(i=0;i<width;i++)

					 for(j=0;j<height;j++)

					{
						 pix = im[((int)(x0-h +i) + (int)(w*(y0-h+j)))];
						 subb_im[i + width*j] = pix;

					}

	return;

}




int Fitting_constraints(double tfr_fit, double cgx_fit, double cgy_fit, double fstar2, double tf)
{
	int constraint = 0;

	if(tfr_fit > 0.49999 ||   tfr_fit < 0.43 || fabs( cgx_fit - cgx) > 0.6 || fabs(cgy_fit- cgy)>0.6  ){ constraint = 1;}

    // || fstar2 > tf*tfr +100 ||  fstar2 < tf*tfr -100 ||tf> 6600.

	// || fstar2 > tf*tfr +200 ||  fstar2 < tf*tfr -100 ||tf> 6600.  )  tfr_fit < 0.43 ||

	return constraint;
}



/*
 * Function that receives the two star parameters and stocks them in an n = 7 array. This is a
 * void function so it doesn’t return any argument, it acts directly on the pointer array attributing
 * the value on each index.
 *
 * Arguments: 1. the double pointer array 2-8 the values of the parameters that we wish to stock
 * Returns: void
 *
 */


double Deg_to_Rad(double deg)
{
	double rad= 0. ;

	rad = deg*(M_PI/180.0);

	return rad;
}


/*************************************************************************************/
/*************************************************************************************/
/*************************************************************************************/
/*************************************************************************************/
/*************************************************************************************/
/*************************************************************************************/
/*************************************************************************************/
/*************************************************************************************/


double Min_Max_Diff(double max, double min)
{
	double diff= 0.;

	diff = (max-min);
	return diff;
}

double Steps_func(double min,double max,int nb)
{
	double step= 0.;
	double diff = 0.;

	diff =  Min_Max_Diff(max, min);
	step = diff/(nb);
	printf("step = %f \n", step);
	return step;

}






/*double *PSF_candidate(double *im, int mesh, int w, int h)
{
	double *sub;
	int n, i, j;
	double pix = 0.;
	double dist_max = 15.;
    double dist_min = 5.;
    int critiria;
    double x = 10. , y = 13.;
    double max_pix = 0.1;
	n = 0;
    printf("Searching for psf candidates: \n");
	for(i=mesh;i<w-mesh;i++)
	{
		for(j=mesh;j<h-mesh;j++)
		{
			sub=Sub_Image(im, mesh, i, j, w);
			pix = sub[i + w*j];
			n =n +1;
            max_pix = Maxi_val( sub,  mesh,  w);
			critiria = PSF_candidate_critiria(pix,max_pix,dist_max,dist_min,x, y, i, j);

			if(critiria)
			{
				printf("pix is : %f and max_pix %f \n", pix, max_pix);
			}



			pix = 0.;
			free(sub);


		}


	}

	return sub;

} */


/*int PSF_candidate_critiria(double pix,double max_pix, double dist_max, double dist_min, double x0, double y0, double i, double j)
{
	int critiria = 0;
    double d =0.;
    double pix_max = 90.;
    double pix_min = 13.;




    d = sqrt(pow(i-x0,2) + pow(j-y0,2));

    if(pix==max_pix )
    {
    	critiria = 1;
    }

	return critiria;

}


*/


/*void Three_parameter_solution(double t, double d, double r, double s, double cgx, double cgy, double t_f, double *pp)
{

	int i,j;
	double chi_2_min= 10000000.;
	int ndim = 3, ndim2, ndim22;
	double three_parms[ndim] ;
	double **p;
	double *yy;
	double ftol = 0.00001;
	int nfunk= 0.;


	ndim2=ndim+1; ndim22=ndim+2;


	yy=(double *)malloc(ndim22*sizeof(double));
	if(yy==NULL)
			  {
			     err(-1,"%s:%d malloc(%lu) failed",__FILE__,__LINE__,ndim22*sizeof(double*));
			  }

	p=(double **)malloc(ndim22*sizeof(double *));
	for(i=1;i<=ndim2;i++) p[i]=(double *)malloc(ndim2*sizeof(double));

    distance_fix = d;
    ratio_fix = r;
    theta_fix = t;

	printf("Testing the fix values for theta = %f, distance = %f, ratio = %f \n", theta_fix, distance_fix, ratio_fix);

	three_parms[0] = cgx ;
	three_parms[1] = cgy;
	three_parms[2] = t_f;




	for(i=0;i<ndim;i++) for(j=0;j<ndim2;j++) p[j+1][i+1]=three_parms[i];
	for(i=0;i<ndim;i++) p[i+2][i+1] += s;


	for(i=1;i<=ndim+1;i++)  {


							yy[i]=Chi23sol_function(p[i]);

							}
	printf("entering amoeba \n");
	amoeba(p,yy,ndim,ftol,Chi23sol_function,&nfunk);
	//printf("here 2 \n");
	printf("nfunk = %d \n", nfunk);


	for(i=1;i<=ndim2;i++) {
							if (yy[i] <= chi_2_min){
							chi_2_min = yy[i];
							pp[0] = yy[i];
							pp[1] = p[i][1];
							pp[2] = p[i][2];
							pp[3] = p[i][3];
							printf("chi2 = %f \n", chi_2_min);

												}
							}


	//printf("here \n");
	for(i=1;i<=ndim+1;i++)  { free(p[i]);}

	free(p);
	free(yy);



	return;

}  */




/*
 * Function that fits the three out of the six parameters of the system. For each theta, distance and flux ratio
 * the code fits the gravitational center coordinates and the total flux using amoeba (or other in the future).
 * The function receives the initial values and calculates the chi2 value. Then it searches for the best fit
 * that will be the solution with the minimum chi2 value. The final solution of the three parameter system and
 * the chi2 value are stocked in the pp pointer that is being called by reference.
 *
 * Arguments : 1. the angle theta 2. the source lens distance 3. the total flux ratio 4. the search space for amoeba
 * 5,6. the x,y initial gravitational center coordinates 7. the best fit three parameter solution pointer.
 *
 * Assigns the Global arguments : theta_fix, distance_fix, ratio_fix
 */



///////////////////////////////////////////////////////////////////////////////////////////////////////////////////
///////////////////////////////////////////////////////////////////////////////////////////////////////////////////
/////////////////////////////////////////////////// USE CASES /////////////////////////////////////////////////////
///////////////////////////////////////////////////////////////////////////////////////////////////////////////////
///////////////////////////////////////////////////////////////////////////////////////////////////////////////////


void Three_parameter_solution(double t, double d, double r, double s, double cgx, double cgy, double t_f, double *pp)
{

	int i,j;
	double chi_2_min= 10000000000000.;
	int ndim = 4, ndim2, ndim22;
	double parms[ndim] ;
	double **p;
	double *yy;
	double ftol = 0.00001;
	int nfunk= 0.;

    /* Allocation dynamique */
	ndim2=ndim+1; ndim22=ndim+2;


	yy=(double *)malloc(ndim22*sizeof(double));
	if(yy==NULL)
			  {
			     err(-1,"%s:%d malloc(%lu) failed",__FILE__,__LINE__,ndim22*sizeof(double*));
			  }

	p=(double **)malloc(ndim22*sizeof(double *));
	for(i=1;i<=ndim2;i++) p[i]=(double *)malloc(ndim2*sizeof(double));

    distance_fix = d;
    ratio_fix = r;
    theta_fix = t;

	printf("Testing the fix values for theta = %f, distance = %f, ratio = %f \n", theta_fix, distance_fix, ratio_fix);

	parms[0] = cgx ;
	parms[1] = cgy;
	parms[2] = t_f;
	parms[3] = background;
    printf("background = %f \n",parms[3]);




	for(i=0;i<ndim;i++) for(j=0;j<ndim2;j++) p[j+1][i+1]=parms[i];
	for(i=0;i<ndim;i++) p[i+2][i+1] += s;
	/*printf("s = %f \n", s);*/

	for(i=1;i<=ndim+1;i++)  {

							//printf("i = %d, p_i = %f \n", i, p[i]);
							yy[i]=Chi23sol_function(p[i]);
							//printf("yy = %f \n", yy[i]);
							}
	printf("entering amoeba \n");
	amoeba(p,yy,ndim,ftol,Chi23sol_function,&nfunk);
	//printf("here 2 \n");
	printf("nfunk = %d \n", nfunk);


	for(i=1;i<=ndim2;i++) {
		                    // Stoking the set of parameters with the minimum chi2
							if (yy[i] <= chi_2_min){
							chi_2_min = yy[i];
							pp[0] = yy[i];
							pp[1] = p[i][1];
							pp[2] = p[i][2];
							pp[3] = p[i][3];
							pp[4] = p[i][4];
							printf("chi2 inside = %f \n", chi_2_min);

												}
							}


	//printf("here \n");
	for(i=1;i<=ndim+1;i++)  { free(p[i]);}
	/*printf("here \n");*/
	free(p);
	free(yy);



	return;

}




/*
 * Function that fits the six parameters of the system. The code fits theta, distance, flux ratio
 * the gravitational center coordinates and the total flux using amoeba (or other in the future).
 * The function receives the initial values and calculates the chi2 value. Then it searches for the best fit
 * that will be the solution with the minimum chi2 value. The final solution of the six parameter system and
 * the chi2 value are stocked in the pp pointer that is being called by reference.
 *
 * Arguments : 1. pointer that contains the best fit solution of the three parameters best-fit and the d,r,t
 * to which the best-fit solution belongs to. 2. a pointer of the search space for amoeaba.The values of this
 * array are given as argument and read by the config file. 3 the best fit six parameter solution pointer.
 */


void Six_parameter_solution(double *sol, double *s, double *pp)
{
	int i, j;
    double chi_2_min = 10000000000000.;
	int ndim = 7, ndim2 = 0, ndim22 = 0 ;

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
	/* Print the table before adding s */
	//for(i=0;i<ndim;i++) for(j=0;j<ndim2;j++) printf("pij = %f\n",p[j+1][i+1] );
	for(i=0;i<ndim;i++) p[i+2][i+1] += s[i];
	/* Print the table after adding s */
	//
	for(i=0;i<ndim;i++) for(j=0;j<ndim2;j++) printf(" AFTER pij = %f\n",p[j+1][i+1] );
	for(i=1;i<=ndim+1;i++)  {
							//printf("i = %d \n", i);
							yy[i]=Chi2_function_sized(p[i]);
							//printf("yy = %f \n", yy[i]);
						}

	amoeba(p,yy,ndim,ftol,Chi2_function_sized,&nfunk);
	printf("nfunk = %d \n", nfunk);


	for(i=1;i<=ndim2;i++) {
		                printf("yy after amoeba : %f \n", yy[i]);
						if (yy[i] < chi_2_min){
						   chi_2_min = yy[i];
						   //printf("yy_i = %f \n",yy[i] );
						   Input_Preparation(pp,yy[i],p[i][1],p[i][2], p[i][3], p[i][4], p[i][5], p[i][6],p[i][7] );
			     		   
													}
								}
	
	for(i=1;i<=ndim+1;i++)  { free(p[i]);}
	free(p);
	//printf("free yy\n");
	free(yy);


	return;
}

/*
 * Ten_parameter_solution : Same role as Six_parameter_solution, but for
 * the 3-star model (10 free parameters instead of 7). sol/pp layout:
 *   [1]=x_cg [2]=y_cg [3]=tf [4]=sky
 *   [5]=theta2 [6]=d2 [7]=mu2   (star2 relative to star1)
 *   [8]=theta3 [9]=d3 [10]=mu3  (star3 relative to star1)
 * pp[0] receives the winning chi2, matching sol/pp elsewhere in the code.
 *
 * There is no grid-search stage feeding this (a full grid over 6 shape
 * parameters would be prohibitively expensive) -- sol should be seeded
 * from a good initial guess, e.g. the already-converged 2-star solution
 * for [1..7] (mapping its theta/distance/ratio to theta2/d2/mu2) plus a
 * starting guess for theta3/d3/mu3 taken from the 2-star residual's
 * brightest leftover pixel, with a small mu3.
 */
void Ten_parameter_solution(double *sol, double *s, double *pp)
{
	int i, j;
    double chi_2_min = 10000000000000.;
	int ndim = 10, ndim2 = 0, ndim22 = 0 ;

	double **p;
	double *yy;
	double ftol = 0.00001;
	int nfunk=0.;

	ndim2=ndim+1; ndim22=ndim+2;

	yy=(double *)malloc(ndim22*sizeof(double));
	if(yy==NULL)
		  {
		     err(-1,"%s:%d malloc(%lu) failed",__FILE__,__LINE__,ndim22*sizeof(double*));
		  }

	p=(double **)malloc(ndim22*sizeof(double *));
	for(i=1;i<=ndim2;i++) p[i]=(double *)malloc(ndim2*sizeof(double));

	for(i=0;i<ndim;i++) for(j=0;j<ndim2;j++) p[j+1][i+1]=sol[i+1];
	for(i=0;i<ndim;i++) p[i+2][i+1] += s[i];

	for(i=1;i<=ndim+1;i++)  {
							yy[i]=Chi2_function_sized_3star(p[i]);
						}

	amoeba(p,yy,ndim,ftol,Chi2_function_sized_3star,&nfunk);
	printf("nfunk = %d \n", nfunk);

	for(i=1;i<=ndim2;i++) {
		                printf("yy after amoeba : %f \n", yy[i]);
						if (yy[i] < chi_2_min){
						   chi_2_min = yy[i];
						   pp[0] = yy[i];
						   for(j=1;j<=ndim;j++) pp[j] = p[i][j];
													}
								}

	for(i=1;i<=ndim+1;i++)  { free(p[i]);}
	free(p);
	free(yy);


	return;
}

/*
 * Im_reconstruction_psf : Function that reconstructs the image of the source and lens using the information
 * (cgx, cgy, distance, theta and total flux ratio). The code receives the solution and calls Param_equation,
 * which is the function that calculates the parameters for each star, given the model. Then the function
 * creates two vectors, one for each star by interpolating and shifting the grid towards the posistion of
 *  each star. If we want the positions and and fluxes printed, then the function prints on the screen and on
 *  a file. Finally, the code assembles the two vectors, multiplies the flux of each star with the each vector.
 *
 *  Important point, the vectors have the same size as the psf grid, which should be larger than the final image
 *  that we reconstruct. We do this because it is important to use as much more details of the psf model of each
 *  star as possible, if the image is larger than the psf, there will be "blind" spots in the model image that we
 *  create.
 *
 *  Arguments: 1. set of model parameters (params:cgx, cgy, total flux ratio, theta and distance)
 *  2. the pointer carrying the bitmap allocated memory adress (mode_tab) and 3. the logic argument to print or not to print
    Calls: Param_equations, interpolation_grid, write_file(stb), write_image(stb)
 */


/*
 * The function that calculates the parameters for each star. It calculates the x,y coordinates and the flux values for
 * each star, using the gravitational center coordinates, the total flux, the angle, star distance and total flux ratio.
 * This is a void function so it doesn’t return any argument, it acts directly on the pointer array attributing the value
 * on each index.
 *
 * Arguments: 1,2. the gravitational center x,y coordinates, 3. the total flux, 4. the theta angle 5. the star distance,
 * 6. the total flux ratio and 7. the pointer array where the results will be stocked
 */

/*
 * Star_position_penalty : Returns a smooth (quadratic) penalty for a star
 * offset (dx, dy) that pushes the PSF interpolation grid query outside its
 * valid domain [0, psf_wh). Bspline/splin2 silently return 0 flux for
 * out-of-bounds queries, which makes the chi2 landscape flat (and
 * therefore gradient-free for amoeba) once a star position drifts far
 * enough off the grid. This penalty replaces that flatness with a smooth
 * slope back toward the valid region, scaled by how far out of bounds the
 * position is, instead of a hard wall.
 *
 * Arguments: 1,2. the (dx, dy) offset passed to Bspline for this star
 * Returns: penalty (double), 0. if the position is comfortably in-bounds
 */
/*
 * Physical_bounds_penalty : Returns a smooth (quadratic) penalty for a
 * (distance, ratio) pair that falls outside physically sensible bounds.
 * distance must be positive (it's a magnitude); ratio must be a genuine
 * flux fraction in [0,1]. We use the configured search-grid bounds
 * (distance_min/max, tf_ratio_min/max) as the soft prior, with some
 * margin so the continuous refinement can still move a bit past the
 * discrete grid points used for the initial coarse search, rather than
 * hard-clipping exactly at the grid edges.
 *
 * Arguments: 1. distance  2. ratio
 * Returns: penalty (double), 0. if comfortably within bounds
 */
double Physical_bounds_penalty(double distance, double ratio)
{
    double penalty = 0.;
    double penalty_scale = 1.0e8;
    double margin;

    /* distance must be positive; also keep it from straying too far
     * below/above the configured search range */
    margin = 0.5*(distance_max - distance_min);
    if (margin < 0.1) margin = 0.1;
    if (distance < distance_min - margin) {
        double excess = (distance_min - margin) - distance;
        penalty += penalty_scale * excess*excess;
    }
    if (distance > distance_max + margin) {
        double excess = distance - (distance_max + margin);
        penalty += penalty_scale * excess*excess;
    }

    /* ratio must be a genuine flux fraction; also keep it near the
     * configured physical prior range */
    margin = 0.5*(tf_ratio_max - tf_ratio_min);
    if (margin < 0.02) margin = 0.02;
    if (ratio < tf_ratio_min - margin) {
        double excess = (tf_ratio_min - margin) - ratio;
        penalty += penalty_scale * excess*excess;
    }
    if (ratio > tf_ratio_max + margin) {
        double excess = ratio - (tf_ratio_max + margin);
        penalty += penalty_scale * excess*excess;
    }
    /* hard physical floor regardless of configured prior: ratio can
     * never be negative or exceed 1 (it's a flux fraction) */
    if (ratio < 0.) {
        penalty += penalty_scale * ratio*ratio;
    }
    if (ratio > 1.) {
        double excess = ratio - 1.;
        penalty += penalty_scale * excess*excess;
    }

    return penalty;
}

/*
 * Physical_bounds_penalty_3star : Same idea as Physical_bounds_penalty,
 * but treats star2 and star3 differently:
 *
 *   - star2's (d2, mu2) reuses Physical_bounds_penalty as before -- d2 is
 *     the primary companion, whose separation you generally have a real,
 *     informed prior for (from theory, other instruments, etc.), encoded
 *     in distance_min/max.
 *
 *   - star3's (d3, mu3) is NOT constrained to that same prior range. A
 *     candidate 3rd star / crowding contaminant could sit anywhere within
 *     the fitting aperture -- reusing d2's tight, informed range here was
 *     found to artificially cap d3 below the true separation. Instead,
 *     d3 is only required to stay within [min_star_separation, aper_rad]
 *     (a genuine physical bound: chi2 has no information at all beyond
 *     the fitting aperture, so there's nothing to constrain d3 against
 *     out there anyway), plus the same physical flux-fraction floor/
 *     ceiling on mu3 as Physical_bounds_penalty applies.
 *
 * Plus one constraint specific to 3+ stars: mu2+mu3 must stay below 1,
 * since star1's flux fraction is (1-mu2-mu3) and must remain positive.
 */
double Physical_bounds_penalty_3star(double d2, double mu2, double d3, double mu3)
{
    double penalty = 0.;
    double penalty_scale = 1.0e8;
    double excess;
    double d3_min, d3_max, margin;

    penalty += Physical_bounds_penalty(d2, mu2);

    /* d3: independent, aperture-scaled range instead of d2's informed prior */
    d3_min = (min_star_separation > 0.) ? min_star_separation : 1.0;
    d3_max = (aper_rad > 0.) ? aper_rad : 5.0;
    margin = 0.5*(d3_max - d3_min);
    if (margin < 0.1) margin = 0.1;
    if (d3 < d3_min - margin) {
        excess = (d3_min - margin) - d3;
        penalty += penalty_scale * excess*excess;
    }
    if (d3 > d3_max + margin) {
        excess = d3 - (d3_max + margin);
        penalty += penalty_scale * excess*excess;
    }
    if (mu3 < 0.) {
        penalty += penalty_scale * mu3*mu3;
    }
    if (mu3 > 1.) {
        excess = mu3 - 1.;
        penalty += penalty_scale * excess*excess;
    }

    if (mu2 + mu3 > 0.999) {
        excess = (mu2 + mu3) - 0.999;
        penalty += penalty_scale * excess*excess;
    }

    return penalty;
}

/*
 * Minimum_separation_penalty : Hard physical floor preventing two stars
 * from collapsing onto (nearly) the same position. This is deliberately
 * separate from Physical_bounds_penalty's distance_min/max range -- that
 * range encodes a *prior expectation* of where the true companion
 * separation should be (soft, informative), whereas this encodes a
 * *structural* requirement (two genuinely distinct point sources cannot
 * be arbitrarily close -- if they were, they wouldn't be resolvable
 * as separate sources in the first place, and the fit would just be
 * using the second PSF as a free shape-correction term for the first,
 * which is not a meaningful "extra star" detection).
 *
 * Arguments: 1. d, the separation between two stars (pixels)
 *            2. min_sep, the minimum physically-meaningful separation
 * Returns: penalty (double), 0. if d >= min_sep
 */
double Minimum_separation_penalty(double d, double min_sep)
{
    double penalty = 0.;
    double penalty_scale = 1.0e9;
    double excess;

    if (min_sep <= 0.) min_sep = 1.0; /* safe fallback if left unset */

    if (d < min_sep) {
        excess = min_sep - d;
        penalty = penalty_scale * excess*excess;
    }
    return penalty;
}

double Star_position_penalty(double dx, double dy)
{
    double limit, excess_x, excess_y;
    double penalty_scale = 1.0e10;

    limit = (double)(psf_wh/2 - h_s);
    if (limit < 1.) limit = 1.;

    excess_x = fabs(dx) - limit;
    excess_y = fabs(dy) - limit;
    if (excess_x < 0.) excess_x = 0.;
    if (excess_y < 0.) excess_y = 0.;

    return penalty_scale * (excess_x*excess_x + excess_y*excess_y);
}

/*
 * Im_reconstruction_psf_1star : Same as Im_reconstruction_psf but for a
 * single star. Builds the model image from one PSF interpolated at
 * (dx, dy), scaled by flux, plus a constant background/sky term.
 *
 * Arguments: star_par = [dx, dy, flux, background]
 *            model_tab: pre-allocated output array, sub_width_global^2
 *            prnt: if 1, print/log the fitted position like the 2-star version
 * Global arguments: psf, psf_wh, h_s, sub_width_global
 * Returns: void (fills model_tab)
 */
void Im_reconstruction_psf_1star(double *star_par, double *model_tab, int prnt)
{
	int i, j;

    DATA_TYPE *vec1;

    FILE *par;

    vec1 =(DATA_TYPE *)malloc(psf_wh*psf_wh*sizeof(DATA_TYPE));

    for(i=0;i<psf_wh*psf_wh;i++){vec1[i] = 0.;}

    star_position_penalty = Star_position_penalty(-star_par[0], -star_par[1]);

    spline_allocate();
    Bspline(psf,vec1,-star_par[0], -star_par[1]);

    if(prnt==1){
    	par= fopen("model_coordinates_1star.txt", "a+");
    	if (par == NULL)
    	    {
    	        printf("File does not exists \n");
    	        return;
    	    }
    	fprintf(par, "%.4f    %.4f    %.4f \n", star_par[0]+ sub_width_global/2,
    		star_par[1]+ sub_width_global/2, star_par[2]);
    	fclose(par);

    	printf("x1 = %f y1 = %f f1 = %f \n", star_par[0]+ sub_width_global/2,
    		star_par[1]+ sub_width_global/2, star_par[2]);}

    for(i=0;i<2*h_s+1;i++)
    {
            for(j=0;j<2*h_s+1;j++)
            {
            	model_tab[i + sub_width_global*j] = star_par[2]* vec1[i +psf_wh/2 - h_s + psf_wh*(j+psf_wh/2 - h_s)]
						+ star_par[3];

             }
     }

    free(vec1);
    spline_deallocate();

	return;

}


void Im_reconstruction_psf(double *star_par, double *model_tab, int prnt)
{

/* The parms matrix starts from 1 and not 0 to match amoeba needs. If I want to use the
 * original parameters matrix I should re-initialise it so that it begins from +1 */

	int i, j;

    DATA_TYPE *vec1, *vec2;

    FILE *par;

    vec1 =(DATA_TYPE *)malloc(psf_wh*psf_wh*sizeof(DATA_TYPE));
	vec2 =(DATA_TYPE *)malloc(psf_wh*psf_wh*sizeof(DATA_TYPE));

    /*
     * star_par will contain the x1, y1 and x2, y2 coordinates of each star in the coordinate system
     * of the central pixel of the frame
     * in addition to the F1 and F2 fluxes of each star calculated from the flux ratio provided.
     */


    /**************** PSF  construction or model ****************/
    // Initialisation of the star vectors
    for(i=0;i<psf_wh*psf_wh;i++){vec1[i] = 0.;}
    for(i=0;i<psf_wh*psf_wh;i++){vec2[i] = 0.;}

    star_position_penalty = Star_position_penalty(-star_par[0], -star_par[1])
                           + Star_position_penalty(-star_par[2], -star_par[3]);

    spline_allocate();
    Bspline(psf,vec1,-star_par[0], -star_par[1]);
    Bspline(psf2,vec2,-star_par[2], -star_par[3]);

    /******  Printing results routine, will become a function soon   *********/
    if(prnt==1){
    	par= fopen("model_coordinates.txt", "a+");
    	if (par == NULL)
    	    {
    	        printf("File does not exists \n");
    	        return;
    	    }
    	//fprintf(par, "X1     Y1     X2      Y2     F1     F2 \n");
    	fprintf(par, "%.4f    %.4f    %.4f     %.4f    %.4f    %.4f \n", star_par[0]+ sub_width_global/2,
    		star_par[1]+ sub_width_global/2 ,star_par[2]+ sub_width_global/2, star_par[3]+ sub_width_global/2
     , star_par[4], star_par[5]);
    	fclose(par);

    	printf("x1 = %f y1 = %f x2 = %f y2 = %f f1 = %f f2 = %f \n", star_par[0]+ sub_width_global/2,
    		star_par[1]+ sub_width_global/2 ,star_par[2]+ sub_width_global/2, star_par[3]+ sub_width_global/2
     , star_par[4], star_par[5]);}

    /****************************************************************************/
    //printf("here 1\n");

    for(i=0;i<2*h_s+1;i++)
    {
            for(j=0;j<2*h_s+1;j++)
            {
            	model_tab[i + sub_width_global*j] = star_par[4]* vec1[i +psf_wh/2 - h_s + psf_wh*(j+psf_wh/2 - h_s)]
						+  star_par[5] * vec2[i +psf_wh/2 - h_s+ psf_wh*(j+psf_wh/2 - h_s)] + star_par[6];

             }
     }


    free(vec1);
	free(vec2);
    spline_deallocate();

	return;

}


/*
 * Im_reconstruction_psf_3star : Same as Im_reconstruction_psf but for a
 * 3-star system. Builds the model image from three PSFs (psf, psf2, psf3
 * -- allowing each star to use a different PSF model, e.g. if colour
 * information is available for some stars but not others), each
 * interpolated at its own position, scaled by its own flux, plus a
 * constant background/sky term.
 *
 * Arguments: star_par = [x1,y1,x2,y2,x3,y3,phi1,phi2,phi3,background]
 *            (10 elements; the first 9 typically come straight from
 *            Param_equations_3star, with background appended by the
 *            caller)
 *            model_tab: pre-allocated output array, sub_width_global^2
 *            prnt: if 1, print/log the fitted positions
 * Global arguments: psf, psf2, psf3, psf_wh, h_s, sub_width_global
 * Returns: void (fills model_tab)
 */
void Im_reconstruction_psf_3star(double *star_par, double *model_tab, int prnt)
{
	int i, j;

    DATA_TYPE *vec1, *vec2, *vec3;

    FILE *par;

    vec1 =(DATA_TYPE *)malloc(psf_wh*psf_wh*sizeof(DATA_TYPE));
	vec2 =(DATA_TYPE *)malloc(psf_wh*psf_wh*sizeof(DATA_TYPE));
	vec3 =(DATA_TYPE *)malloc(psf_wh*psf_wh*sizeof(DATA_TYPE));

    for(i=0;i<psf_wh*psf_wh;i++){vec1[i] = 0.;}
    for(i=0;i<psf_wh*psf_wh;i++){vec2[i] = 0.;}
    for(i=0;i<psf_wh*psf_wh;i++){vec3[i] = 0.;}

    star_position_penalty = Star_position_penalty(-star_par[0], -star_par[1])
                           + Star_position_penalty(-star_par[2], -star_par[3])
                           + Star_position_penalty(-star_par[4], -star_par[5]);

    spline_allocate();
    Bspline(psf, vec1,-star_par[0], -star_par[1]);
    Bspline(psf2,vec2,-star_par[2], -star_par[3]);
    Bspline(psf3,vec3,-star_par[4], -star_par[5]);

    if(prnt==1){
    	par= fopen("model_coordinates_3star.txt", "a+");
    	if (par == NULL)
    	    {
    	        printf("File does not exists \n");
    	        return;
    	    }
    	fprintf(par, "%.4f    %.4f    %.4f    %.4f    %.4f    %.4f \n",
    		star_par[0]+ sub_width_global/2, star_par[1]+ sub_width_global/2,
    		star_par[2]+ sub_width_global/2, star_par[3]+ sub_width_global/2,
    		star_par[4]+ sub_width_global/2, star_par[5]+ sub_width_global/2);
    	fclose(par);

    	printf("x1 = %f y1 = %f x2 = %f y2 = %f x3 = %f y3 = %f f1 = %f f2 = %f f3 = %f \n",
    		star_par[0]+ sub_width_global/2, star_par[1]+ sub_width_global/2,
    		star_par[2]+ sub_width_global/2, star_par[3]+ sub_width_global/2,
    		star_par[4]+ sub_width_global/2, star_par[5]+ sub_width_global/2,
    		star_par[6], star_par[7], star_par[8]);}

    for(i=0;i<2*h_s+1;i++)
    {
            for(j=0;j<2*h_s+1;j++)
            {
            	model_tab[i + sub_width_global*j] = star_par[6]* vec1[i +psf_wh/2 - h_s + psf_wh*(j+psf_wh/2 - h_s)]
						+  star_par[7] * vec2[i +psf_wh/2 - h_s+ psf_wh*(j+psf_wh/2 - h_s)]
						+  star_par[8] * vec3[i +psf_wh/2 - h_s+ psf_wh*(j+psf_wh/2 - h_s)]
						+  star_par[9];

             }
     }

    free(vec1);
	free(vec2);
	free(vec3);
    spline_deallocate();

	return;

}


/*
 * Function that returns the chi2 value for the 3-parameter solution. The function receives the cgx, cgy
 * and total flux values, calls the Input_Preparation function to stock all the 6 star parameter in the
 * adapted array format, then creates the image of the star model parameters and finally calls the Chi_square
 * function to calculate the chi2 value between the original image and the model image. Finally it returns
 * the chi2 value.
 *
 * !!!! My main concern with this function is the memory leak potential. !!!!!!!!
 *
 * Arguments: array containing the cgx, cgy and total flux fitted values
 * Global arguments : theta_fix, distance_fix, ratio_fix, Sub_im_global, sub_width_global
 * Returns: chi2 (double) value
 *
 */



double Chi23sol_function(double *t_p)
{

	double *im_model;

	int ndim = 8;
	double parms[ndim];
	double chi2 = 0.;

	double star_par[ndim-1];
	int constraint = 0;

    im_model = (double *)malloc(sub_width_global*sub_width_global*sizeof(double));
    /*
     * 1. chi2, 2. x_cg 3. y_cg 4. total flux 5. sky 6. theta 7. separation 8. total flux ratio
     */
    Input_Preparation(parms,0.0, t_p[1], t_p[2], t_p[3],t_p[4], theta_fix, distance_fix, ratio_fix );
    /*
     * Will create parms table that contains : 1.chi2 2. x_cg 3. y_cg 4. total flux
     *  5. theta 6. separation 7. total flux ratio 8. sky
     */
    Param_equations(parms[1], parms[2],parms[3], parms[4], parms[5], parms[6], star_par);
    star_par[6] = parms[7];
    Im_reconstruction_psf(star_par,im_model,0);
   // if(parms[6]>0.4999||  fabs(parms[1] - cgx)>0.6 || fabs(parms[2]- cgy)>0.6 || star_par[5] > t_p[3]*tfr +100 ||  star_par[5] < t_p[3]*tfr -100){chi2 = 100000.;}
    //else{chi2  = Chi_square(im_model, Sub_im_global, sub_width_global, sub_width_global);}
    constraint = Fitting_constraints(parms[6], parms[1], parms[2], star_par[5], t_p[3]);
    chi2  = Chi_square(im_model, Sub_im_global, sub_width_global, sub_width_global);
    chi2 += star_position_penalty;
    //if(constraint){chi2 = 10000.;}
    if(parms[6]>0.499999 || parms[6]< 0.01){chi2 = 100000.;}
    free(im_model);

    return chi2;

}

double Chi2_function_sized(double *parms)
{

    double *im_model;
    double chi2 = 0.;
    int ndim = 8;
    double tab[ndim];
    double star_par[ndim-1];
    double sx, sy;

    sx = aper_rad; sy = aper_rad;
    im_model = (double *)malloc(sub_width_global*sub_width_global*sizeof(double));

    Input_Preparation(tab, 0.0,parms[1], parms[2], parms[3], parms[4], parms[5], parms[6], parms[7] );
    Param_equations(tab[1], tab[2],tab[3], tab[4], tab[5], tab[6], star_par);
    star_par[6] = tab[7];
    Im_reconstruction_psf(star_par,im_model,0);
    
    chi2 = Chi_square_sized( im_model,  Sub_im_global, sub_width_global, sub_width_global, sx, sy);
    chi2 += star_position_penalty;
    chi2 += Physical_bounds_penalty(tab[5], tab[6]);
   
    //if(tab[6] >0.499999 || tab[6]< 0.001){chi2 = 100000.;}
    //if(constraint || tab[5]< 0.1){chi2 = 10000.;}

    free(im_model);

    return chi2;

}


/*
 * Chi2_function_sized_3star : Same role as Chi2_function_sized, but for
 * the 3-star model. Parameter convention (matching the "sky right after
 * total flux" convention used throughout, established in Chi23sol_function
 * and Chi2_function_python):
 *   parms[1] = x_cg      parms[2] = y_cg      parms[3] = total flux (tf)
 *   parms[4] = sky
 *   parms[5] = theta2     parms[6] = d2      parms[7] = mu2   (star2 rel. to star1)
 *   parms[8] = theta3     parms[9] = d3      parms[10] = mu3  (star3 rel. to star1)
 *
 * Unlike Chi2_function_sized, this does NOT go through Input_Preparation
 * (that helper's fixed 8-slot shuffle doesn't generalize to 10 params
 * without real risk of silently mis-mapping indices again) -- parameters
 * are passed straight through to Param_equations_3star instead.
 */
double Chi2_function_sized_3star(double *parms)
{
    double *im_model;
    double chi2 = 0.;
    double star_par[10];
    double sx, sy;
    double sep_12, sep_13, sep_23;

    sx = aper_rad; sy = aper_rad;
    im_model = (double *)malloc(sub_width_global*sub_width_global*sizeof(double));

    Param_equations_3star(parms[1], parms[2], parms[3],
                           parms[5], parms[6], parms[7],
                           parms[8], parms[9], parms[10],
                           star_par);
    star_par[9] = parms[4]; /* background/sky */

    Im_reconstruction_psf_3star(star_par, im_model, 0);

    chi2 = Chi_square_sized(im_model, Sub_im_global, sub_width_global, sub_width_global, sx, sy);
    chi2 += star_position_penalty;
    chi2 += Physical_bounds_penalty_3star(parms[6], parms[7], parms[9], parms[10]);

    /* Prevent any pair of stars from collapsing onto (nearly) the same
     * position -- computed from the actual reconstructed positions
     * rather than d2/d3 alone, since nothing else constrains the
     * star2-star3 separation directly. */
    sep_12 = sqrt(pow(star_par[2]-star_par[0],2) + pow(star_par[3]-star_par[1],2));
    sep_13 = sqrt(pow(star_par[4]-star_par[0],2) + pow(star_par[5]-star_par[1],2));
    sep_23 = sqrt(pow(star_par[4]-star_par[2],2) + pow(star_par[5]-star_par[3],2));
    chi2 += Minimum_separation_penalty(sep_12, min_star_separation);
    chi2 += Minimum_separation_penalty(sep_13, min_star_separation);
    chi2 += Minimum_separation_penalty(sep_23, min_star_separation);

    free(im_model);

    return chi2;

}


///////////////////////////////////////////////////////////////////////////////////////////////////////////////////
///////////////////////////////////////////////////////////////////////////////////////////////////////////////////
/////////////////////////////////////////////////// ADAPTORS //////////////////////////////////////////////////////
///////////////////////////////////////////////////////////////////////////////////////////////////////////////////
///////////////////////////////////////////////////////////////////////////////////////////////////////////////////



void Scale_table(double *s_tab,double s, double theta_factor, double d_factor, double tfr_factor)
{


	s_tab[0] = 0.03;
	s_tab[1] = 0.03;
	s_tab[2] = 0.5;
	s_tab[3] = 1.;
	s_tab[4] = theta_factor*0.1;
	s_tab[5] = d_factor*s*1.;
	s_tab[6] = tfr_factor*0.1;

	return;
}

void Input_Preparation(double *tab, double indx0, double indx1, double indx2, double indx3, double indx4, double indx5, double indx6, double indx7)
{

	tab[0] = indx0;
	tab[1] = indx1;
	tab[2] = indx2;
	tab[3] = indx3;
	tab[4] = indx5;
	tab[5] = indx6;
	tab[6] = indx7;
	tab[7] = indx4;

	return;
}




void read_config(char *filename)
{

	FILE *file;

	char   s[256],s2[256];


	if(!(file=fopen(filename,"r")))
	     {printf("Oops...cannot find any configuration file...Goodbye !\n"); exit(0)
	;}

	while(feof(file) == 0)
	 {
	   fgets(s,256,file);
	   sscanf(s,"%s",s2);
         /*if(!(strncmp(s2,"width",5)))
	   {
	   	sscanf(s,"%s %i",s2,&w);
	   }
	   if(!(strncmp(s2,"height",6)))
	   {
	   	sscanf(s,"%s %i",s2,&h);
	   }
	   if(!(strncmp(s2,"x1",2)))
	   {
	    sscanf(s,"%s %lf",s2,&x1);
	   }
	   if(!(strncmp(s2,"y1",2)))
	   {
	    sscanf(s,"%s %lf",s2,&y11);
	   }
	   if(!(strncmp(s2,"x2",2)))
	   {
	   	sscanf(s,"%s %lf",s2,&x2);
	   }
	   if(!(strncmp(s2,"y2",2)))
	   {
	   	sscanf(s,"%s %lf",s2,&y2);
	   }
	   if(!(strncmp(s2,"x0",2)))
	   {
	   	sscanf(s,"%s %lf",s2,&x0);
	   }
	   if(!(strncmp(s2,"y0",2)))
	   {
	   	sscanf(s,"%s %lf",s2,&y00);
	   }
	   if(!(strncmp(s2,"psf_w",5)))
	   {
	    sscanf(s,"%s %i",s2,&psf_w);
	   }*/
	   if(!(strncmp(s2,"h_s",3)))
	   {
	    sscanf(s,"%s %i",s2,&h_s);
	   }
	   if(!(strncmp(s2,"xi0",3)))
	   {
	   	sscanf(s,"%s %lf",s2,&xi0);
	   }
	   if(!(strncmp(s2,"yi0",3)))
	   {
	   	sscanf(s,"%s %lf",s2,&yi0);
	   }
	   if(!(strncmp(s2,"theta_min",9)))
	   {
	    sscanf(s,"%s %lf",s2,&theta_min);
	   }
	   if(!(strncmp(s2,"theta_max",9)))
	   {
	   	sscanf(s,"%s %lf",s2,&theta_max);
	   }
	   if(!(strncmp(s2,"distance_min",12)))
	   {
	   	sscanf(s,"%s %lf",s2,&distance_min);
	   }
	   if(!(strncmp(s2,"distance_max",12)))
	   {
	   	sscanf(s,"%s %lf",s2,&distance_max);
	   }
	   if(!(strncmp(s2,"tf_ratio_min",12)))
	   {
	   	sscanf(s,"%s %lf",s2,&tf_ratio_min);
	   }
	   if(!(strncmp(s2,"tf_ratio_max",12)))
	   {
	   	sscanf(s,"%s %lf",s2,&tf_ratio_max);
	   }
	   if(!(strncmp(s2,"nb",2)))
	   {
	    sscanf(s,"%s %i",s2,&nb);
	   }
	   if(!(strncmp(s2,"im_file",7)))
	   {
	    sscanf(s,"%s %s",s2,&im_file);
	   }
	   if(!(strncmp(s2,"sub_im_file",11)))
	   {
	   	 sscanf(s,"%s %s",s2,&sub_im_file);
	   }
	   if(!(strcmp(s2,"psf_file")))
	   {
	   	sscanf(s,"%s %s",s2,&psf_file);
	   }
           if(!(strncmp(s2,"psf_file2",9)))
           {
                sscanf(s,"%s %s",s2,&psf_file2);
           }
	   if(!(strncmp(s2,"sol3_im_file",12)))
	   {
	   	sscanf(s,"%s %s",s2,&sol3_im_file);
	   }
	   if(!(strncmp(s2,"final_im_file",13)))
	   {
	   	sscanf(s,"%s %s",s2,&final_im_file);
	   }
       if(!(strncmp(s2,"res_file",8)))
       {
            sscanf(s,"%s %s",s2,&res_file);
       }
       if(!(strncmp(s2,"result_file",11)))
       {
            sscanf(s,"%s %s",s2,&result_file);
       }
       if(!(strncmp(s2,"chi2map_file",12)))
       {
            sscanf(s,"%s %s",s2,&chi2map_file);
       }
       if(!(strncmp(s2,"s_1",3)))
       {
        sscanf(s,"%s %lf",s2,&s_1);
       }
       if(!(strncmp(s2,"s_3",3)))
       {
         sscanf(s,"%s %lf",s2,&s_3);
       }
       if(!(strncmp(s2,"gain",4)))
       {
         sscanf(s,"%s %lf",s2,&gain);
       }
       if(!(strncmp(s2,"aper_rad",8)))
       {
         sscanf(s,"%s %lf",s2,&aper_rad);
       }
       if(!(strncmp(s2,"no_zone_rad",11)))
       {
          sscanf(s,"%s %i",s2,&no_zone_rad);
       }
       if(!(strncmp(s2,"d_min",5)))
       {
          sscanf(s,"%s %i",s2,&d_min);
       }
       if(!(strncmp(s2,"pix_min",7)))
       {
          sscanf(s,"%s %lf",s2,&pix_min);
       }
       if(!(strcmp(s2,"ron")))
       {
         sscanf(s,"%s %lf",s2,&ron);
       }
	 }
	fclose(file);
    printf("psf2 file = %s \n", psf_file2);
    printf("psf file = %s \n", psf_file);

	 return;

}

/*************************************************************************************/
/*************************************************************************************/
/*************************************************************************************/
