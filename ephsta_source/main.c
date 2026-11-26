/*
 * code.c
 *
 *  Created on: 3 Jul 2024
 *      Author: natalia
 */

#include "short.h"
#include "types.h"
#include "external.h"



int main(int argc,char *argv[])
{
  int    i,j, k, n;
  char   config_file[256];
  //char   mcmc[256];
  //int i_mcmc = 0, i_fit=1;

  /************************************/
  /* Initialisation of the tables */
  double *tab_im;     /* Table of observed image reading*/
  double *tab_im_simu; /* Final image simulated for all 6 parameters best fit*/
        /* Table of the sub-image or mesh, not sure how to call it yet */
  /***********************************************/
  /* Read observational image */
  int    width , height;
  double t_f;             /*Total flux of the image*/
  /* Test my chi2 solution tables*/
  double sol[8];           /*Matrix of the 6 parameters best fit solution*/
  double sol_three[8];     /*Matrix of the 3 solution best fit values*/
  double sol_seven[8];    /*Matrix of the 7 solution best fit values */
  double *tab_im_sol3;   /*Image of the 3 solution best fit */
  double parms_p[5] ;      /* Matrix to use if I wish to make a fits of the best solution parameters result*/
  //double *im_model;
  double star_par_4[7];
  /* Used for the refinement of the final solution */
  double star_par_7[7];
  double *chi2_map;
  double chi_23 = 0., xcg3 =0., ycg3 = 0., tf3=0., theta3 = 0.,sep3 = 0., ratio3= 0., sky3 = 0.;

  /* Definition of the space parameter to explore */
  /***********************************************/
  double theta = 0., distance = 0., ratio = 0.;
  double step_t, step_d, step_r;
  double chi_2 = 1000000000000000.;
  double *vall;   /*  Values of chi2 at the end of the 6 parameters solution*/
  /***********************************************/
  /***** Sampling parameters ********/

  double s_tab[7];
  double theta_factor, distance_factor, ratio_factor;

  FILE *sol_par;
  FILE *sol_file;
  FILE *chi2_map_file;
  int startfit;



  /**************** File Options ********************/
  /**************************************************/

  /*sprintf(config_file,"config_file");*/
  printf("this code \n");
  sprintf(config_file,"%s",argv[1]);
  
  //sprintf(prepname,"%s",argv[2]);read_im_prep(prepname);
  read_config(config_file);

  printf("config_file = %s file nb = %d, tf_ratio_min = %f, gain= %f, aper_rad=%f \n",config_file, nb, tf_ratio_min, gain, aper_rad);


  /*  psf=readfits("psf1.fits",&psf_w,&psf_w);
    psf2=readfits("psf2.fits",&psf_w,&psf_w);
    printf("Read both psf files \n");
    sub_width_global= 2*h_s+1;
    sub_height_global = 2*h_s +1;
    psf_wh = psf_w;

    test_ImageReconstruction();*/

  /*****************************************************************/
  /* Creation of the observed image of source and lens */
  /*****************************************************/

  startfit=0;
  printf("Reading the image and PSF files: \n");
  
  printf("First we read the image defined as observational %s: \n", im_file);
  tab_im = readfits(im_file,&width,&height);

  

  /**Read of the PSF tables ****/

   psf=readfits(psf_file,&psf_w,&psf_w);
   printf("We read the first psf grid with w = %d, h = %d : \n", psf_w, psf_w);

   psf2=readfits(psf_file2,&psf_w2,&psf_w2);
   printf("We read the second psf grid with w = %d, h = %d : \n", psf_w2, psf_w2);


      /* Check that the image and PSF sizes are compatible before using them */
   if (2*h_s+1 > width || 2*h_s+1 > height)
       errx(1, "the %d x %d cutout (h_s = %d) is larger than the %d x %d image %s",
            2*h_s+1, 2*h_s+1, h_s, width, height, im_file);
   if (psf_w < 2*h_s+1)
       errx(1, "the PSF %s is %d px wide, smaller than the %d px cutout",
            psf_file, psf_w, 2*h_s+1);
   if (psf_w2 != psf_w)
       errx(1, "the two PSFs must have the same size: %s is %d px, %s is %d px",
            psf_file, psf_w, psf_file2, psf_w2);
   
   cg(psf, psf_w, psf_w,&cgx_psf,&cgy_psf,&tf_rad_psf, aper_rad, aper_rad);
   printf("psf1 photocenter coordinates %0.5f %0.5f \n", cgx_psf, cgy_psf);
    
   cg(psf2, psf_w2, psf_w2,&cgx_psf2,&cgy_psf2,&tf_rad_psf2, aper_rad, aper_rad);
   printf("psf photocenter coordinates %0.5f %0.5f \n", cgx_psf2, cgy_psf2);
    
    
   
   sub_width_global= 2*h_s+1;
   sub_height_global = 2*h_s +1;
   n = sub_width_global*sub_height_global;
   psf_wh = psf_w;
       


   // We don't measure the background for Euclid, this is for Keck or HST
   //background = Backgrnd(tab_im, width,  xi0, yi0,0.6);
   

   
   
   printf("We create a bitmap w = %d h = %d of the event at x = %f, y = %f \n", 2*h_s+1, 2*h_s+1, xi0, yi0);
   Sub_im_global=(double *)malloc(n*sizeof(double));
   if(Sub_im_global==NULL)
               		  {
               		     err(-1,"%s:%d malloc(%lu) failed",__FILE__,__LINE__,n*sizeof(double*));
               		  }
   Sub_Image_impair(tab_im, h_s,width/2,width/2,width,Sub_im_global);
   //printf("sub_test %f : \n", sub_im[184]);
   writefits(Sub_im_global,sub_im_file,2*h_s+1,2*h_s+1);
   printf("sub_im done \n");
   
    

   /*****************************************************/
   /* Testing that the values I am reading from my input image are correct*/
   /***********************************************************************/
   theta_fix = theta;
   distance_fix = distance;
   ratio_fix = ratio;
   printf("We then test that the global parameters are correct : \n");

   printf("sub_global_width = %d\n", sub_width_global);

   printf("global_height = %d\n", sub_height_global);
   printf("Fix values for theta = %f, distance = %f, ratio = %f , sizeof_Im_model_global = %lu \n", theta_fix, distance_fix, ratio_fix, sizeof(Im_model_global));
       
       
       
   printf("We also test the total flux of the defined as global image : \n");
   t_f = Sum_of_array(Sub_im_global, sub_width_global*sub_height_global);
   printf("tf_test = %f \n", t_f);


   printf("We also test the CG of the defined as global image : \n");
   cg(Sub_im_global, sub_width_global, sub_height_global, &cgx, &cgy, &tf_rad, aper_rad, aper_rad);
   /*printf("Xcg =  %f , Ycg = %f tf = %f \n", C_g[0], C_g[1], C_g[2]);*/
   printf("Xcg =  %f , Ycg = %f tf = %f \n", cgx, cgy, tf_rad);
   
   //if(i_fit==2){

   if(startfit==0){
   tab_im_sol3 = (double *)malloc(n*sizeof(double));
   if(tab_im_sol3==NULL)
            		  {
            		     err(-1,"%s:%d malloc(%lu) failed",__FILE__,__LINE__,n*sizeof(double*));
            		  }
   tab_im_simu = (double *)malloc(n*sizeof(double));
   if(tab_im_simu==NULL)
            		  {
            		     err(-1,"%s:%d malloc(%lu) failed",__FILE__,__LINE__,n*sizeof(double*));
            		  }

   chi2_map = (double *)malloc(nb*nb*nb*sizeof(double));






    /***********************************************************************/

  	  	  	/****************** Beginning of the best fit solution ******************/
   /*********************************************************************************************/

   /****************** Beginning of the best 3 parameters solution ******************/
   /********************************************************************************/
   printf("Now, we run the chi2 solution equation for exploring the 3 parameter space : \n");


   step_t = Steps_func(theta_min, theta_max, nb);
   step_d = Steps_func(distance_min, distance_max, nb);
   step_r = Steps_func(tf_ratio_min, tf_ratio_max, nb);
       
       
   ratio = tf_ratio_min;

   for(i=0;i<nb;i++){
	  theta = theta_min;
	  for(j=0;j<nb;j++){
		  distance = distance_min;
		  for(k=0;k<nb;k++){
			  printf("# *** Inside loop check that i = %d j = %d k = %d \n", i, j, k);
			  Three_parameter_solution(theta,distance, ratio, s_1, cgx, cgy, tf_rad,parms_p);
			  printf("#Last results : chi_2 = %f x_cg = %f y_cg= %f tf = %f sky = %f \n", parms_p[0], parms_p[1], parms_p[2], parms_p[3], parms_p[4]);
			  printf("#Chi_2 before the if : %f \n",chi_2);

			  chi2_map[i*j*k] = parms_p[0];
			  chi2_map_file= fopen(chi2map_file, "a+");
			  fprintf(chi2_map_file, "%.4f   %.4f   %.4f   %.4f   %.4f \n",  parms_p[0], ratio, distance, ratio*distance*distance, theta );
			  fclose(chi2_map_file);
			  printf("chi2_map = %f and parmap0 %f  \n", chi2_map[i*j*k],parms_p[0] );
			 if (parms_p[0]<chi_2)
			  {
				  chi_2 = parms_p[0];
				  //printf("chi2 = %f \n", chi_2);
				  Input_Preparation(sol_three, parms_p[0],parms_p[1], parms_p[2], parms_p[3], parms_p[4], theta_fix, distance_fix, ratio_fix);
			  }
			  distance = distance + step_d;
		  }
		  theta = theta + step_t;
	  }
	  ratio = ratio + step_r;
   }
   Three_parameter_solution(sol_three[4],sol_three[5], sol_three[6], s_1, sol_three[1], sol_three[2], sol_three[3],parms_p);
   printf("# chi_2 = %f x_cg = %f y_cg= %f tf = %f sky = %f theta = %f distance = %f ratio = %f \n", sol_three[0], sol_three[1], sol_three[2], sol_three[3],sol_three[7],sol_three[4], sol_three[5], sol_three[6]);
   Param_equations(sol_three[1], sol_three[2],sol_three[3], sol_three[4], sol_three[5], sol_three[6], star_par_4);
   star_par_4[6] = sol_three[7];

   Im_reconstruction_psf(star_par_4,tab_im_sol3,1);
   writefits(tab_im_sol3,sol3_im_file,sub_width_global,sub_width_global);
   chi_23 = sol_three[0]; xcg3 =sol_three[1]; ycg3 = sol_three[2]; tf3=sol_three[3]; theta3 = sol_three[4];sep3 = sol_three[5];
   ratio3= sol_three[6]; sky3 = sol_three[7];
   printf("# End of 3 parameters solution \n");

   /******************** End of the best 3 parameters solution *********************/
   /********************************************************************************/

   /****************** Beginning of the best 6 parameters solution ******************/
   /********************************************************************************/

   printf("Finally we refine the 6 parameters solution : \n");


   /* Calculation of the normalisation factor for the simplex research space */

   theta_factor = Min_Max_Diff(theta_max, theta_min);
   distance_factor =  Min_Max_Diff(distance_max, distance_min);
   ratio_factor =  Min_Max_Diff(tf_ratio_max, tf_ratio_min);

   Scale_table(s_tab,s_3, theta_factor, distance_factor, ratio_factor);
   //printf("stab1 = %f stab2=%f \n", s_tab[1],s_tab[2]);
   printf("s3 = %f \n",s_3);

   sol_seven[0] =chi_23; sol_seven[1] =xcg3;sol_seven[2] = ycg3;
   sol_seven[3] = tf3 ; sol_seven[4] = sky3; sol_seven[5] =theta3;
   sol_seven[6] = sep3; sol_seven[7] = ratio3;
   sol_file= fopen("model_solutions_3.dat", "a+");
   if (sol_file == NULL)
   {
         	   printf("File does not exist \n");

   }
   fprintf(sol_file, "%.5f    %.5f    %.5f     %.5f    %.5f   %.5f   %.5f %.4f\n", sol_seven[1],
		   sol_seven[2] ,sol_seven[3], sol_seven[4], sol_seven[5], sol_seven[6], sol_seven[7], sol_seven[0]);
   fclose(sol_file);
   printf("sol three as input :chi_2 = %f x_cg = %f y_cg= %f tf = %f sky = %f theta = %f distance = %f ratio = %f \n", sol_seven[0], sol_seven[1], sol_seven[2], sol_seven[3],sol_seven[4], sol_seven[5], sol_seven[6], sol_seven[7]);
       
       
   Six_parameter_solution(sol_seven, s_tab, sol);


   Param_equations(sol[1], sol[2],sol[3], sol[4], sol[5], sol[6], star_par_7);
   star_par_7[6] = sol[7];
   Im_reconstruction_psf(star_par_7,tab_im_simu,1);
   writefits(tab_im_simu,final_im_file,sub_width_global,sub_height_global);

   printf("Final solution of the simplex : chi_2 = %f x_cg = %f y_cg= %f tf = %f theta = %f distance = %f ratio = %f sky = %f \n",sol[0], sol[1], sol[2], sol[3], sol[4], sol[5], sol[6] , sol[7]);
   sky = sol[7];


   /******************** End of the best 6 parameters solution *********************/
   /********************************************************************************/


   printf("End of 6 parameters solution \n");
   sol_par= fopen(result_file, "w+");
   if (sol_par == NULL)
   {
        printf("File does not exists %s \n", result_file);

   }
   fprintf(sol_par, "Xcg     Ycg     background     sep    TFR     theta     chi2 \n");
   fprintf(sol_par, "%.4f    %.4f    %.4f     %.4f    %.4f   %.4f        %.4f \n", sol[1],
                  sol[2] ,sol[7], sol[5], sol[6], sol[4], sol[0]);
   fclose(sol_par);


   /******************** End of the best fit solution *********************/
   /***********************************************************************/

   vall =(double *)malloc(sub_width_global*sub_width_global*sizeof(double));
          if(vall==NULL)
                    {
                       err(-1,"%s:%d malloc(%lu) failed",__FILE__,__LINE__,n*sizeof(double*));
                    }

          for(i=0;i<sub_width_global;i++) for(j=0;j<sub_width_global;j++) vall[i + sub_width_global*j] = Sub_im_global[i + sub_width_global*j] - tab_im_simu[i + sub_width_global*j] ;

          chi_2 = Sum_of_array(vall, n);
      writefits(vall,res_file,sub_width_global,sub_width_global);
      sol_file= fopen("model_solutions.dat", "a+");
      if (sol_file == NULL)
      {
      	           printf("File does not exist \n");

      }
      fprintf(sol_file, "%.5f    %.5f    %.5f     %.5f    %.5f   %.5f   %.5f %.4f\n", sol[1],
      	                     sol[2] ,sol[3], sol[4], sol[5], sol[6], sol[7], sol[0]);
      fclose(sol_file);

   /*********************************************** End of the game ***********************************************/
   /***************************************************************************************************************/





   /* Free the allocated memory at the end of the routine */
   /*free(tab_im);*/
   //printf("ok \n");
   //free(sub_im);

   free(tab_im_simu);
   free(tab_im_sol3);
   free(vall);
   free(chi2_map);
      
   //free(psf_vec);
   //free(Bpsf);
   }
   printf("ok \n");

   printf("the if worked \n");
   printf("background = %f , gain = %f \n", background, gain);



}

