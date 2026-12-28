/* Isolated per-worker full-library kernels. Exact double Horner order, all rows,
 * same PCHIP slopes, same node clipping, exactly 38 bisection steps.
 * Do not enable reassociation, fast-math, contractions or reduced precision. */
#include <stdint.h>
#include <math.h>
#include <float.h>
#ifdef _WIN32
#define API __declspec(dllexport)
#else
#define API __attribute__((visibility("default")))
#endif
static inline double value(const double* t,double x) {
    return ((t[0]*x+t[1])*x+t[2])*x+t[3];
}
static inline int signum(double f) {return (f>0)-(f<0);}
static inline double endpoint(double h0,double h1,double m0,double m1) {
    double slope=((2.0*h0+h1)*m0-h0*m1)/(h0+h1);
    if (signum(slope)!=signum(m0))return 0.;
    if (signum(m0)!=signum(m1) && fabs(slope)>3.*fabs(m0))return 3.*m0;
    return slope;
}
#define CAP 256
static inline void interp(int n,const double *x,const double *y,double *p) {
    double h[CAP],s[CAP],d[CAP];
    for(int j=0;j<n-1;j++){
        h[j]=x[j+1]-x[j];
        s[j]=(y[j+1]-y[j])/h[j];
    }
    d[0]=endpoint(h[0],h[1],s[0],s[1]);
    d[n-1]=endpoint(h[n-2],h[n-3],s[n-2],s[n-3]);
    for(int j=1;j<n-1;j++){
        if(signum(s[j-1])!=signum(s[j]) || s[j-1]==0. || s[j]==0.) d[j]=0.;
        else{
            double l=2.*h[j]+h[j-1],r=h[j]+2.*h[j-1];
            d[j]=1./((l/s[j-1]+r/s[j])/(l+r));
        }
    }
    for(int j=0;j<n-1;j++){
        double t=(d[j]+d[j+1]-2.*s[j])/h[j];
        p[4*j]=t/h[j];
        p[4*j+1]=(s[j]-d[j])/h[j]-t;
        p[4*j+2]=d[j];
        p[4*j+3]=y[j];
    }
}
static inline int bracket(int n,const double *x,double v,int j) {
    if(v>=x[j] && v<x[j+1])return j;
    int l=0,r=n-1;
    while(r>l+1){int m=(l+r)/2;if(x[m]<=v)l=m;else r=m;}
    return l;
}
/* Mach coefficients for the single active Mach interval in [id,alpha,channel,4] order. */
API int query(const double *coef,const double *nodes,int count,int n,double dm,double target,
              double *a,double *drag,uint8_t *ok){
    if(n<3 || n>CAP || count<1||!isfinite(dm)|| !isfinite(target))return -1;
    double y[CAP],p[CAP*4],z[CAP];
    for(int k=0;k<count;k++){
        const double *b=coef+k*n*8;
        for(int i=0;i<n;i++){
            y[i]=value(b+i*8,dm);z[i]=value(b+i*8+4,dm);
            if(!isfinite(y[i])||!isfinite(z[i])||(i && !(y[i]>y[i-1])))return 1;
        }
        ok[k]=y[0]<=target && target<=y[n-1];
        interp(n,nodes,y,p);
        double l=nodes[0],r=nodes[n-1];int j=n/2;
        for(int step=0;step<38;step++){
            double mid=(l+r)/2.;
            j=bracket(n,nodes,mid,j);
            double lift=value(p+j*4,mid-nodes[j]);
            if(lift<target)l=mid;else r=mid;
        }
        a[k]=(l+r)/2.;
        j=bracket(n,nodes,a[k],j);
        interp(n,nodes,z,p);
        drag[k]=ok[k]?value(p+j*4,a[k]-nodes[j]):INFINITY;
    }
    return 0;
}
/* All ordinates and Mach boundaries retained. Output contains one pair per geometry. */
API void envelope(const double *coef,int count,int n,int first,int last,
                  const int32_t *im,const double *dm,int m,
                  double * restrict lo,double * restrict hi) {
    for(int i=0;i<count;i++){lo[i]=INFINITY;hi[i]=-INFINITY;}
    for(int h=0;h<m;h++){
        double x=dm[h];
        for(int j=first;j<=last;j++){
            const double *p=coef+((int64_t)im[h]*n+j)*count*4;
            for(int k=0;k<count;k++){
                double v=((p[k]*x+p[k+count])*x+p[k+2*count])*x+p[k+3*count];
                lo[k]=lo[k]<v?lo[k]:v;
                hi[k]=hi[k]>v?hi[k]:v;
            }
        }
    }
}
