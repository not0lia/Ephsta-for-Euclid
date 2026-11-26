#include "short.h"
#include "types.h"
//#include "Glb.h"

extern double aper_rad;

void cg(double *im, int w, int h, double *cgx, double *cgy, double *tf_rad, double fit_radx, double fit_rady)
{

	int i, j;
	double x,y;
    double tab[w*h];
    *cgx = 0.;
    *cgy = 0.;
    *tf_rad = 0.;
	//double rad = 2*fit_rad + 1;
	printf("rad = %f w/2 = %d \n", fit_radx, w/2);
	if(fit_radx>w/2){printf("You are off the grid, choose smaller fitting radius \n");}
	else{
	
    for(i=0;i<w*h;i++)tab[i]=0.;
    for(i=0;i<w*h;i++)tab[i]=im[i];
    
    i=0;
	for(i=0;i<w;i++)
			 for(j=0;j<h;j++)
			{
				 /*  We need to do this to make sure that */
				 x = (double)(i-w/2);
				 y = (double)(j-h/2);


				 /*x = fabs(x);
				 y= fabs(y);*/

				/* y = (double)(j);
				 x = (double)(i);*/

				 if (pow(x*x/(fit_radx*fit_radx) + y*y/(fit_rady*fit_rady),1./2 ) < 1)
				 {
                     *tf_rad = *tf_rad + im[i + w*j];
                     *cgx = *cgx +x*im[i + w*j];
					 *cgy = *cgy + y*im[i + w*j];
					 
					 //printf("%f %f %d %d \n",x, y,i, j);
					 tab[j*w + i] = 0.;
				 }
			}
    if (*tf_rad > 0) {*cgx = *cgx/(*tf_rad); *cgy = *cgy/(*tf_rad);}

	printf("The Cg output is : %f %f %f\n",*cgx, *cgy, *tf_rad);
    writefits(tab, "cg_table.fits", w, h);
	}
    
	return ;


}


/*double TF(double *im, int w, int h)
{
	int n;
	double t_flux;
	n = w*h;
	t_flux = Sum_of_array(im,n);

	return t_flux;
}*/
