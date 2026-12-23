// Pythagorean three-body problem in quadruple precision (Taylor series, order K).
// Offset 1e-10 in one body's x; difference from the reference run, positions only and with velocities.
// g++ -O2 -std=gnu++17 three_body_quad.cpp -lquadmath && ./a.out <order> <log10 tolerance>
#include <quadmath.h>
#include <cstdio>
#include <cstdlib>
#include <vector>
#include <cmath>
typedef __float128 Q; const int M=40; int K=28; Q tol=1e-30Q; const Q m[3]={3,4,5};
struct S{Q x[3][2],v[3][2];};
Q step(S&s,Q hmax){ static Q X[3][2][M],V[3][2][M],d[3][2][M],r2[3][M],w[3][M]; int a[3]={0,0,1},b[3]={1,2,2};
 for(int i=0;i<3;i++)for(int c=0;c<2;c++){X[i][c][0]=s.x[i][c];V[i][c][0]=s.v[i][c];}
 for(int n=0;n<K;n++){ for(int p=0;p<3;p++){ for(int c=0;c<2;c++)d[p][c][n]=X[b[p]][c][n]-X[a[p]][c][n];
   Q t=0; for(int j=0;j<=n;j++)for(int c=0;c<2;c++)t+=d[p][c][j]*d[p][c][n-j]; r2[p][n]=t;
   if(!n)w[p][0]=1/(t*sqrtq(t)); else{Q u=0;for(int j=1;j<=n;j++)u+=(-1.5Q*j-(n-j))*r2[p][j]*w[p][n-j]; w[p][n]=u/(n*r2[p][0]);}}
  Q A[3][2]={}; for(int p=0;p<3;p++)for(int c=0;c<2;c++){Q t=0;for(int j=0;j<=n;j++)t+=d[p][c][j]*w[p][n-j]; A[a[p]][c]+=m[b[p]]*t;A[b[p]][c]-=m[a[p]]*t;}
  for(int i=0;i<3;i++)for(int c=0;c<2;c++){X[i][c][n+1]=V[i][c][n]/(n+1);V[i][c][n+1]=A[i][c]/(n+1);}}
 Q mx=0,mv=0; for(int i=0;i<3;i++)for(int c=0;c<2;c++){mx=fmaxq(mx,fmaxq(fabsq(X[i][c][K]),fabsq(V[i][c][K])));mv=fmaxq(mv,fmaxq(fabsq(X[i][c][K-1]),fabsq(V[i][c][K-1])));}
 Q h=fminq(powq(tol/mx,1.0Q/K),powq(tol/mv,1.0Q/(K-1)))*0.7Q; if(h>hmax)h=hmax;
 for(int i=0;i<3;i++)for(int c=0;c<2;c++){Q x=0,v=0;for(int n=K;n>=0;n--){x=x*h+X[i][c][n];v=v*h+V[i][c][n];}s.x[i][c]=x;s.v[i][c]=v;} return h;}
std::vector<S> run(int body,Q off){S s={{{1,3},{-2,-1},{1,-1}},{}}; if(body>=0)s.x[body][0]+=off; std::vector<S> o;
 for(int T=1;T<=64;T++){Q t=0;while(t<1)t+=step(s,1-t);o.push_back(s);}return o;}
void last(){S s={{{1,3},{-2,-1},{1,-1}},{}};Q t=0;while(t<70)t+=step(s,70-t);Q dx=s.x[1][0]-s.x[2][0],dy=s.x[1][1]-s.x[2][1],vx=s.v[1][0]-s.v[2][0],vy=s.v[1][1]-s.v[2][1],cx=(4*s.x[1][0]+5*s.x[2][0])/9-s.x[0][0],cy=(4*s.x[1][1]+5*s.x[2][1])/9-s.x[0][1];printf("t=70: bodies 4,5 pair energy %.3f, body 3 at %.2f\n",(double)(10*(vx*vx+vy*vy)/9-20/sqrtq(dx*dx+dy*dy)),(double)sqrtq(cx*cx+cy*cy));}
double E(const S&s){Q e=0;for(int i=0;i<3;i++){e+=m[i]*(s.v[i][0]*s.v[i][0]+s.v[i][1]*s.v[i][1])/2;for(int j=i+1;j<3;j++){Q a=s.x[i][0]-s.x[j][0],b=s.x[i][1]-s.x[j][1];e-=m[i]*m[j]/sqrtq(a*a+b*b);}}return (double)e;}
int main(int c,char**v){ if(c>1)K=atoi(v[1]); if(c>2)tol=powq(10,atoi(v[2])); if(c>3){last();return 0;} auto r=run(-1,0); printf("order %d tol %.0e  E(64)=%.15f\n",K,(double)tol,E(r[63]));
 for(double off:{1e-10,1e-13})for(int b=0;b<3;b++){auto z=run(b,off);double mp=0;int tm=0;printf(" offset %.0e body %d:",off,b+1);
  for(int t=0;t<64;t++){Q p=0,q=0;for(int i=0;i<3;i++)for(int k=0;k<2;k++){Q a=z[t].x[i][k]-r[t].x[i][k],w=z[t].v[i][k]-r[t].v[i][k];p+=a*a;q+=w*w;}
   double P=(double)sqrtq(p),W=(double)sqrtq(p+q); if(P>mp){mp=P;tm=t+1;} if(t==35||t==49||t==63)printf("  t=%d pos %.3g all %.3g",t+1,P,W);}
  printf("  | max pos %.3g at t=%d\n",mp,tm);}}
