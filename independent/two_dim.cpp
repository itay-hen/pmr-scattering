// Scattering of a lead particle from a hard-core magnet on a chain (--dim 1) or a square lattice (--dim 2):
// joint-space PMR walk series for the self-energy Sigma of the contact state (lead site 0, one magnon at the origin).
//   ball : deterministic sum on the neighbourhoods of depth 1..--depth (sparse conjugate gradients)
//   mc   : plain forward-walk Monte Carlo on the infinite lattice (no truncation)
//   gmc  : ball of depth --inner summed exactly, remainder sampled through the residual identity,
//          guided by the solution on the ball of depth --depth, with splitting of heavy walkers
// Options: --J --U --V --g --E --depth --inner --cycles --threads --seed --max --nmax --fac
// Build:   g++ -O3 -std=c++17 -o two_dim two_dim.cpp -lpthread
#include <cstdio>
#include <cstdlib>
#include <cmath>
#include <vector>
#include <string>
#include <unordered_map>
#include <algorithm>
#include <random>
#include <thread>
#include <complex>
#include <cstring>
using namespace std;
static int NMAX=1000; static int DIM=2; static double J=0.75,U=1,V=0.5,g=3,E=0;
static const int OFF=512, ORG=OFF*1024+OFF;
static const int DIRS[4]={1,-1,1024,-1024};
struct St{ int l; vector<int> s; };            // l>=0 (even lead sector), s sorted occupied sites
static inline int ndir(){return DIM==1?2:4;}
static int pairs(const vector<int>&s){int p=0;for(size_t i=0;i<s.size();i++)for(size_t j=i+1;j<s.size();j++){int d=s[j]-s[i];if(d==1||d==1024)p++;}return p;}
static inline bool has(const vector<int>&s,int x){for(int y:s)if(y==x)return true;return false;}
static double diag(const St&z){double d=8.0*z.s.size()-U*pairs(z.s);if(z.l==0)d-=V+(has(z.s,ORG)?1.5*g:0);return d;}
static inline bool isp(const St&z){return z.l==0&&z.s.size()==1&&z.s[0]==ORG;}
// enumerate moves: callback(type, a, b, amp); type 0 lead hop to l=a, 1 magnon hop a->b, 2 flip origin
template<class F> static void moves(const St&z,F f){
  if(z.l==0)f(0,1,0,sqrt(2.0)); else{ f(0,z.l+1,0,1.0); f(0,z.l-1,0,z.l==1?sqrt(2.0):1.0);}  
  for(int x:z.s)for(int k=0;k<ndir();k++){int y=x+DIRS[k];if(!has(z.s,y))f(1,x,y,J);}
  if(z.l==0&&!(z.s.size()==1&&z.s[0]==ORG))f(2,0,0,g);
}
static St apply(const St&z,int t,int a,int b){St w=z;if(t==0)w.l=a;else if(t==1){for(int&x:w.s)if(x==a)x=b;sort(w.s.begin(),w.s.end());}
  else{auto it=find(w.s.begin(),w.s.end(),ORG);if(it!=w.s.end())w.s.erase(it);else{w.s.push_back(ORG);sort(w.s.begin(),w.s.end());}}return w;}
static string key(const St&z){string k((z.s.size()+1)*4,0);memcpy(&k[0],&z.l,4);if(!z.s.empty())memcpy(&k[4],z.s.data(),z.s.size()*4);return k;}

static void ball(int dmax,long maxstates){
  unordered_map<string,int> id; vector<St> st; vector<int> dep;
  St p; p.l=0; p.s={ORG}; id[key(p)]=0; st.push_back(p); dep.push_back(0);
  vector<int> rp(1,0),ci; vector<double> cv;            // CSR of K among ball states (index 0 = p)
  vector<long> shell(dmax+1,0);
  // BFS; rows are built after all states known, so first enumerate
  for(size_t i=0;i<st.size();i++){ if(dep[i]==dmax)continue; St z=st[i];
    moves(z,[&](int t,int a,int b,double){St w=apply(z,t,a,b); if(w.s.empty()||(int)w.s.size()>NMAX)return; string k=key(w); if(!id.count(k)){id[k]=st.size();st.push_back(w);dep.push_back(dep[i]+1);} });
    if((long)st.size()>maxstates){printf("# state limit reached\n");break;} }
  size_t n=st.size(); vector<double> D(n);
  for(size_t i=0;i<n;i++){ St z=st[i]; D[i]=diag(z)-E; shell[dep[i]]++;
    moves(z,[&](int t,int a,int b,double amp){St w=apply(z,t,a,b); if(w.s.empty())return; auto it=id.find(key(w)); if(it!=id.end()){ci.push_back(it->second);cv.push_back(amp);} });
    rp.push_back(ci.size()); }
  // for each depth d: Sigma_d = b^T M_d^{-1} b on states 1..n with dep<=d ; warm-started CG
  vector<double> x(n,0),bv(n,0); for(int k=rp[0];k<rp[1];k++)bv[ci[k]]=cv[k];
  long cum=0; double dmin=1e300; for(size_t i=1;i<n;i++)dmin=min(dmin,D[i]);
  printf("# dim=%d J=%g U=%g V=%g g=%g E=%g  min diagonal D=%g\n",DIM,J,U,V,g,E,dmin);
  for(int d=1;d<=dmax;d++){ cum+=shell[d];
    auto act=[&](const vector<double>&v,vector<double>&o){ for(size_t i=1;i<n;i++){ if(dep[i]>d){o[i]=0;continue;} double s=D[i]*v[i]; for(int k=rp[i];k<rp[i+1];k++){int j=ci[k]; if(j&&dep[j]<=d)s-=cv[k]*v[j];} o[i]=s; } };
    vector<double> r(n,0),q(n,0),pp(n,0),zz(n,0); act(x,q); double rz=0,b2=0;
    for(size_t i=1;i<n;i++){ if(dep[i]>d)continue; r[i]=bv[i]-q[i]; zz[i]=r[i]/D[i]; pp[i]=zz[i]; rz+=r[i]*zz[i]; b2+=bv[i]*bv[i]; }
    int it=0; bool ok=true; for(;it<5000;it++){ double rr=0; for(size_t i=1;i<n;i++)rr+=r[i]*r[i]; if(rr<1e-26*b2)break; act(pp,q); double pq=0; for(size_t i=1;i<n;i++)pq+=pp[i]*q[i]; if(pq<=0){ok=false;break;} double al=rz/pq;
      double rz2=0; for(size_t i=1;i<n;i++){ if(dep[i]>d)continue; x[i]+=al*pp[i]; r[i]-=al*q[i]; zz[i]=r[i]/D[i]; rz2+=r[i]*zz[i]; } double be=rz2/rz; rz=rz2; for(size_t i=1;i<n;i++)if(dep[i]<=d)pp[i]=zz[i]+be*pp[i]; }
    double sig=0; for(size_t i=1;i<n;i++)sig+=bv[i]*x[i];
    double A=E-diag(p)+sig, v=sqrt(4-E*E), W=-V+g*g/A; complex<double> t=complex<double>(0,v)/complex<double>(-W,v);
    printf("depth %2d states %9ld cg %4d %s Sigma %.12f  t %.10f %.10f  T %.10f\n",d,cum,it,ok?"ok":"NOT-POSDEF",sig,t.real(),t.imag(),norm(t)); fflush(stdout); }
}

static void mcrun(long ncyc,int nthr,int nb,unsigned long seed){
  St p; p.l=0; p.s={ORG}; vector<pair<double,St>> start; double Rp=0;
  moves(p,[&](int t,int a,int b,double amp){St w=apply(p,t,a,b); if(w.s.empty())return; start.push_back({amp,w}); Rp+=amp;});
  vector<vector<double>> bins(nthr,vector<double>(nb,0)); vector<double> steps(nthr,0),wmax(nthr,0); vector<long> nmax(nthr,0),lmax(nthr,0);
  auto work=[&](int th){ mt19937_64 rng(seed+7919*th); uniform_real_distribution<double> u(0,1); long per=ncyc/nthr/nb;
    struct Mv{int t,a,b;double amp;}; vector<Mv> mv;
    for(int ib=0;ib<nb;ib++){ double acc=0; for(long c=0;c<per;c++){
      double r=u(rng)*Rp; St z; for(auto&s:start){ if(r<s.first||&s==&start.back()){z=s.second;break;} r-=s.first; }
      double w=Rp;
      for(;;){ steps[th]++; double Dz=diag(z)-E; w/=Dz; mv.clear(); double R=0,kp=0;
        moves(z,[&](int t,int a,int b,double amp){ if(t==0&&a==0&&z.s.size()==1&&z.s[0]==ORG){kp=amp;return;}          // lead hop into p
          if(t==1&&z.l==0&&z.s.size()==1&&b==ORG){kp=amp;return;}                                                    // magnon hop into p
          if(t==2&&z.s.size()==1&&z.s[0]==ORG)return;                                                                // elastic channel
          mv.push_back({t,a,b,amp}); R+=amp; });
        acc+=w*kp; w*=R;                      // w now carries R/D
        if(w<1){ if(u(rng)>=w)break; w=1; }    // roulette keeps weights >= 1 only when the series locally grows
        if(w>wmax[th])wmax[th]=w;
        double r2=u(rng)*R; size_t k=0; for(;k+1<mv.size();k++){ if(r2<mv[k].amp)break; r2-=mv[k].amp; }
        z=apply(z,mv[k].t,mv[k].a,mv[k].b); if((long)z.s.size()>nmax[th])nmax[th]=z.s.size(); if(z.l>lmax[th])lmax[th]=z.l; }
      } bins[th][ib]=acc/per; } };
  vector<thread> T; for(int i=0;i<nthr;i++)T.emplace_back(work,i); for(auto&t:T)t.join();
  double m=0,m2=0; int N=nthr*nb; for(auto&bv:bins)for(double x:bv){m+=x;m2+=x*x;} m/=N; double err=sqrt((m2/N-m*m)/(N-1));
  double st=0,wm=0; long nm=0,lm=0; for(int i=0;i<nthr;i++){st+=steps[i];wm=max(wm,wmax[i]);nm=max(nm,nmax[i]);lm=max(lm,lmax[i]);}
  double v=sqrt(4-E*E); auto tf=[&](double sig){double A=E-diag(p)+sig,W=-V+g*g/A;return complex<double>(0,v)/complex<double>(-W,v);};
  complex<double> t=tf(m); double dt=abs(tf(m+err)-tf(m-err))/2;
  printf("mc dim=%d J=%g U=%g V=%g g=%g E=%g cycles %ld steps %.3g  Sigma %.9f +- %.2e  t %.8f %.8f +- %.1e  T %.8f  maxw %.3g maxmagnons %ld maxl %ld\n",DIM,J,U,V,g,E,ncyc,st,m,err,t.real(),t.imag(),dt,norm(t),wm,nm,lm);
}


// hybrid: exact sum on the ball of depth di, tail sampled with source r = K x on shell di+1 (residual identity),
// importance function = solution of M y = r on the ball of depth dg, constant outside
static void gmc(int di,int dg,long ncyc,int nthr,int nb,unsigned long seed,double fac){
  unordered_map<string,int> id; vector<St> st; vector<int> dep; St p; p.l=0; p.s={ORG}; id[key(p)]=0; st.push_back(p); dep.push_back(0);
  for(size_t i=0;i<st.size();i++){ if(dep[i]==dg)continue; St z=st[i];
    moves(z,[&](int t,int a,int b,double){St w=apply(z,t,a,b); if(w.s.empty())return; string k=key(w); if(!id.count(k)){id[k]=st.size();st.push_back(w);dep.push_back(dep[i]+1);} }); }
  size_t n=st.size(); vector<double> D(n),bv(n,0); vector<int> rp(1,0),ci; vector<double> cv;
  for(size_t i=0;i<n;i++){ St z=st[i]; D[i]=diag(z)-E;
    moves(z,[&](int t,int a,int b,double amp){St w=apply(z,t,a,b); if(w.s.empty())return; auto it=id.find(key(w)); if(it!=id.end()){ci.push_back(it->second);cv.push_back(amp);} }); rp.push_back(ci.size()); }
  for(int k=rp[0];k<rp[1];k++)bv[ci[k]]=cv[k];
  auto solve=[&](int d,const vector<double>&rhs){ vector<double> x(n,0),r(n,0),q(n,0),pp(n,0),zz(n,0); double rz=0,b2=0;
    auto act=[&](const vector<double>&v,vector<double>&o){ for(size_t i=1;i<n;i++){ if(dep[i]>d){o[i]=0;continue;} double s=D[i]*v[i]; for(int k=rp[i];k<rp[i+1];k++){int j=ci[k]; if(j&&dep[j]<=d)s-=cv[k]*v[j];} o[i]=s; } };
    for(size_t i=1;i<n;i++)if(dep[i]<=d){r[i]=rhs[i];zz[i]=r[i]/D[i];pp[i]=zz[i];rz+=r[i]*zz[i];b2+=rhs[i]*rhs[i];}
    for(int it=0;it<20000&&b2>0;it++){ double rr=0; for(size_t i=1;i<n;i++)rr+=r[i]*r[i]; if(rr<1e-26*b2)break; act(pp,q); double pq=0; for(size_t i=1;i<n;i++)pq+=pp[i]*q[i]; double al=rz/pq,rz2=0;
      for(size_t i=1;i<n;i++)if(dep[i]<=d){x[i]+=al*pp[i];r[i]-=al*q[i];zz[i]=r[i]/D[i];rz2+=r[i]*zz[i];} double be=rz2/rz; rz=rz2; for(size_t i=1;i<n;i++)if(dep[i]<=d)pp[i]=zz[i]+be*pp[i]; } return x; };
  vector<double> x=solve(di,bv),rv(n,0); double sigin=0; for(size_t i=1;i<n;i++)sigin+=bv[i]*x[i];
  if(di==0)rv=bv; else for(size_t i=1;i<n;i++)if(dep[i]==di+1){ double s=0; for(int k=rp[i];k<rp[i+1];k++){int j=ci[k]; if(j&&dep[j]<=di)s+=cv[k]*x[j];} rv[i]=s; }
  vector<double> y=solve(dg,rv); double tailb=0; for(size_t i=1;i<n;i++)tailb+=rv[i]*y[i];
  double sh=0; long ns=0; for(size_t i=1;i<n;i++)if(dep[i]==dg){sh+=y[i];ns++;} double psi0=fac*sh/ns; for(size_t i=1;i<n;i++)if(y[i]<psi0)y[i]=psi0;
  vector<int> src; vector<double> cum; double S0=0; for(size_t i=1;i<n;i++)if(rv[i]>0){S0+=rv[i]*y[i];src.push_back(i);cum.push_back(S0);}
  struct Mv{int t,a,b;double amp,ps;int ix;};
  vector<vector<double>> bins(nthr,vector<double>(nb,0)); vector<double> steps(nthr,0),vmax(nthr,0);
  auto work=[&](int th){ mt19937_64 rng(seed+7919*th); uniform_real_distribution<double> u(0,1); long per=ncyc/nthr/nb; vector<Mv> mv;
    for(int ib=0;ib<nb;ib++){ double acc=0; for(long c=0;c<per;c++){
      struct Wk{St z;double pz,v;int ix;}; vector<Wk> stk; { int i0=src[lower_bound(cum.begin(),cum.end(),u(rng)*S0)-cum.begin()]; stk.push_back({st[i0],y[i0],S0,i0}); }
      while(!stk.empty()){ Wk wk=stk.back(); stk.pop_back(); St z=wk.z; double pz=wk.pz,v=wk.v; int ix=wk.ix;
      for(;;){ steps[th]++; double Dz=diag(z)-E; mv.clear(); double S=0;
        moves(z,[&](int t,int a,int b,double amp){ if(t==0&&a==0&&z.s.size()==1&&z.s[0]==ORG)return;
          if(t==1&&z.l==0&&z.s.size()==1&&b==ORG)return;
          if(t==2&&z.s.size()==1&&z.s[0]==ORG)return;
          St w=apply(z,t,a,b); auto it=id.find(key(w)); int jx=it==id.end()?-1:it->second; double ps=jx<0?psi0:y[jx]; mv.push_back({t,a,b,amp,ps,jx}); S+=amp*ps; });
        if(ix>=0&&rv[ix]>0)acc+=v/(pz*Dz)*rv[ix]; v*=S/(pz*Dz);
        if(v<S0){ if(u(rng)*S0>=v)break; v=S0; }
        if(v>vmax[th])vmax[th]=v;
        int ncp=1; if(v>=2*S0){ ncp=(int)(v/S0); v/=ncp; }
        for(int cpy=0;cpy<ncp;cpy++){ double r2=u(rng)*S; size_t j=0; for(;j+1<mv.size();j++){ double c2=mv[j].amp*mv[j].ps; if(r2<c2)break; r2-=c2; }
          if(cpy+1<ncp)stk.push_back({apply(z,mv[j].t,mv[j].a,mv[j].b),mv[j].ps,v,mv[j].ix});
          else{ z=apply(z,mv[j].t,mv[j].a,mv[j].b); pz=mv[j].ps; ix=mv[j].ix; } } }
      } } bins[th][ib]=acc/per; } };
  vector<thread> T; for(int i=0;i<nthr;i++)T.emplace_back(work,i); for(auto&t:T)t.join();
  double m=0,m2=0; int N=nthr*nb; for(auto&b2:bins)for(double yy:b2){m+=yy;m2+=yy*yy;} m/=N; double err=sqrt((m2/N-m*m)/(N-1));
  double stp=0,vm=0; for(int i=0;i<nthr;i++){stp+=steps[i];vm=max(vm,vmax[i]);}
  double vv=sqrt(4-E*E); auto tf=[&](double sig){double A=E-diag(p)+sig,W=-V+g*g/A;return complex<double>(0,vv)/complex<double>(-W,vv);};
  complex<double> t=tf(sigin+m); double dt=abs(tf(sigin+m+err)-tf(sigin+m-err))/2;
  printf("hyb dim=%d J=%g U=%g V=%g g=%g E=%g exact depth %d guide depth %d (%zu states) Sigma_in %.8f tail_in_guide_ball %.3e | cycles %ld steps %.3g tail %.6e +- %.1e  Sigma %.8f +- %.1e  t %.8f %.8f +- %.1e  T %.8f  maxv/S0 %.3g\n",DIM,J,U,V,g,E,di,dg,n,sigin,tailb,ncyc,stp,m,err,sigin+m,err,t.real(),t.imag(),dt,norm(t),vm/S0);
}
int main(int argc,char**argv){ string mode=argv[1]; int dmax=6,din=0; long n=1000000,maxs=20000000; int thr=16; unsigned long seed=1; double fac=1;
  for(int i=2;i+1<argc;i+=2){string a=argv[i];double x=atof(argv[i+1]); if(a=="--dim")DIM=x;else if(a=="--J")J=x;else if(a=="--U")U=x;else if(a=="--V")V=x;else if(a=="--g")g=x;else if(a=="--E")E=x;else if(a=="--depth")dmax=x;else if(a=="--cycles")n=x;else if(a=="--threads")thr=x;else if(a=="--seed")seed=x;else if(a=="--max")maxs=x;else if(a=="--nmax")NMAX=x;else if(a=="--fac")fac=x;else if(a=="--inner")din=x;}
  if(mode=="ball")ball(dmax,maxs); else if(mode=="gmc")gmc(din,dmax,n,thr,8,seed,fac); else mcrun(n,thr,8,seed); }
