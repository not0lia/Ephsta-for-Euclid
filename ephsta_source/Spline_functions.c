/*
 * Spline_functions.c
 *
 *  Created on: 15 Nov 2023
 *      Author: natalia
 */

#include "short.h"
#include "types.h"
#include "spl.h"

void Bspline(DATA_TYPE *vec,DATA_TYPE *Bpsf,double dx, double dy)
{

   int xi1,yi1;

    


   
   splie2(x1a,x2a,vec,psf_wh,psf_wh,y2a);



   for(xi1=0;xi1<psf_wh;xi1++)
   {
     for(yi1=0;yi1<psf_wh;yi1++)
     {
      xxp[yi1]=(DATA_TYPE)xi1+dx;
      yyp[yi1]=(DATA_TYPE)yi1+dy;
     }

     splin2(x1a,x2a,vec,y2a,psf_wh,psf_wh,xxp,yyp,yy,uv,ytmp,yytmp);

     for(yi1=0;yi1<psf_wh;yi1++)
     {
       Bpsf[xi1+yi1*psf_wh]=yy[yi1];
     }
   }


 return;
}

void splie2(DATA_TYPE *x1a,DATA_TYPE *x2a,DATA_TYPE *ya,int m,int n,DATA_TYPE *y2a)
{
	int j;
        DATA_TYPE *u,qm;
        qm=1.0e30;

        if(!(u=(DATA_TYPE *)malloc(m*sizeof(DATA_TYPE))))
           {printf("Cannot allocate\n"); exit(0);}

	for (j=0;j<n;j++)
        {
		spline(x2a,&ya[j*m],m,qm,qm,&y2a[j*m],u);
        }

       free(u);
   return;
}


void spline_allocate()
{
   int i;

   
   if(!(y2a=(DATA_TYPE  *)malloc(psf_wh*psf_wh*sizeof(DATA_TYPE))))
   {printf("Cannot allocate\n"); exit(0);}
   x1a=(DATA_TYPE  *)malloc(psf_wh*sizeof(DATA_TYPE));
   x2a=(DATA_TYPE  *)malloc(psf_wh*sizeof(DATA_TYPE));
   uv=(DATA_TYPE  *)malloc(psf_wh*sizeof(DATA_TYPE));
   ytmp=(DATA_TYPE  *)malloc(psf_wh*sizeof(DATA_TYPE));
   if(!(yytmp=(DATA_TYPE  *)malloc(psf_wh*sizeof(DATA_TYPE))))
   {printf("Cannot allocate\n"); exit(0);}
   xxp=(DATA_TYPE  *)malloc(psf_wh*sizeof(DATA_TYPE));
   yyp=(DATA_TYPE  *)malloc(psf_wh*sizeof(DATA_TYPE));
   yy=(DATA_TYPE  *)malloc(psf_wh*sizeof(DATA_TYPE));
   for(i=0;i<psf_wh;i++) {x1a[i]=(DATA_TYPE)i; x2a[i]=(DATA_TYPE)i;}


   return;
}

void spline_deallocate()
{
   free(y2a);
   free(x1a);
   free(x2a);
   free(uv);
   free(ytmp);
   free(yytmp);
   free(xxp);
   free(yyp);
   free(yy);

   return;
}

void spline(DATA_TYPE *x,DATA_TYPE *y,int n,DATA_TYPE yp1,DATA_TYPE ypn,DATA_TYPE *y2,DATA_TYPE *u)
{
	int i,k;
	DATA_TYPE p,qn,sig,un;




	if (yp1 > 0.99e30)
		y2[0]=u[0]=0.0;
	else {
		y2[0] = -0.5;
		u[0]=(3.0/(x[1]-x[0]))*((y[1]-y[0])/(x[1]-x[0])-yp1);
	}

	for (i=1;i<=n-2;i++) {
		sig=(x[i]-x[i-1])/(x[i+1]-x[i-1]);
		p=sig*y2[i-1]+2.0;

		y2[i]=(sig-1.0)/p;

		u[i]=(y[i+1]-y[i])/(x[i+1]-x[i]) - (y[i]-y[i-1])/(x[i]-x[i-1]);

		u[i]=(6.0*u[i]/(x[i+1]-x[i-1])-sig*u[i-1])/p;
	}

	if (ypn > 0.99e30)
		qn=un=0.0;
	else {
		qn=0.5;
		un=(3.0/(x[n-1]-x[n-2]))*(ypn-(y[n-1]-y[n-2])/(x[n-1]-x[n-2]));
	}
	y2[n-1]=(un-qn*u[n-2])/(qn*y2[n-2]+1.0);
	for (k=n-2;k>=0;k--)
		y2[k]=y2[k]*y2[k+1]+u[k];
}


void splin2(DATA_TYPE *x1a,DATA_TYPE *x2a,DATA_TYPE *ya,DATA_TYPE *y2a,int m,int n,DATA_TYPE *x2,DATA_TYPE *x1,DATA_TYPE *y,DATA_TYPE *u,DATA_TYPE *ytmp,DATA_TYPE *yytmp)
{
	int j;
	DATA_TYPE *vector();



	for (j=0;j<n;j++)
		splint(x2a,&ya[j*m],&y2a[j*m],m,x2[j],&yytmp[j]);


	spline(x1a,yytmp,n,1.0e30,1.0e30,ytmp,u);

	for (j=0;j<n;j++){
          if(x1[j]>-1 && x1[j]<n && x2[j]>-1 && x2[j]<n) splint(x1a,yytmp,ytmp,n,x1[j],&y[j]);
          else y[j]=0.0; }

	return;

}

void splint(DATA_TYPE *xa,DATA_TYPE *ya,DATA_TYPE *y2a,int n,DATA_TYPE x,DATA_TYPE *y)
{
	int klo,khi,k;
	DATA_TYPE h,b,a;

	klo=0;
	khi=n-1;


	while (khi-klo > 1) {
		k=(khi+klo) >> 1;
		if (xa[k] > x) khi=k;
		else klo=k;}



	h=xa[khi]-xa[klo];
	if (h == 0.0) printf("Bad XA input to routine SPLINT\n");
	a=(xa[khi]-x)/h;
	b=(x-xa[klo])/h;


	*y=a*ya[klo]+b*ya[khi]+((a*a*a-a)*y2a[klo]+(b*b*b-b)*y2a[khi])*(h*h)/6.0;
    return;
}

