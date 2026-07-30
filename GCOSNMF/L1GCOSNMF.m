%% L1-regularized GCOSNMF ablation
function [var,loss,timerun,stationarity,orthrecord]=L1GCOSNMF(var,ngmar,maxiteropt,stopindex,r,alphat,lamda,theta,etamax)

if(nargin<8)
    theta=0.5;
end
if(nargin<9)
    etamax=1;
end

ngmar=double(ngmar);
U=max(double(var{1}),0);
V=PolarRetraction(VFromVar(var));
t1=tic;
[Lapk,~]=GraphLaplace(ngmar,5);
degree=full(diag(Lapk));
if(isempty(degree))
    Lapbound=0;
else
    Lapbound=2*max(degree);
end

loss=zeros(1,maxiteropt+1);
timerun=zeros(1,maxiteropt+1);
stationarity=zeros(1,maxiteropt+1);
orthrecord=zeros(1,maxiteropt+1);
loss(1)=ObjectiveValue(U,V,ngmar,Lapk,alphat,lamda);
[stationarity(1),orthrecord(1)]=StationarityValue(U,V,ngmar,Lapk,alphat,lamda,r);
lastiter=maxiteropt;

for i=1:maxiteropt
    UK=U;
    VK=V;

    gradU=U-ngmar*V;
    U=max(U-1/r*gradU-lamda/r,0);

    gradEuclidean=alphat*Lapk*V-ngmar'*U;
    gradV=gradEuclidean-V*((V'*gradEuclidean+gradEuclidean'*V)/2);
    stepbound=norm(gradEuclidean,'fro')+alphat*Lapbound;
    if(stepbound==0)
        stepsize=etamax;
    else
        stepsize=min(etamax,theta/stepbound);
    end
    V=PolarRetraction(V-stepsize*gradV);

    loss(i+1)=ObjectiveValue(U,V,ngmar,Lapk,alphat,lamda);
    [stationarity(i+1),orthrecord(i+1)]=StationarityValue(U,V,ngmar,Lapk,alphat,lamda,r);
    timerun(i+1)=toc(t1);

    check1=norm(U-UK,'fro')^2+norm(V-VK,'fro')^2;
    check2=norm(UK,'fro')^2+norm(VK,'fro')^2;
    Res=sqrt(check1)/max(sqrt(check2),eps);
    stop=stopcheck(Res,timerun,stopindex);
    if(stop==1)
        lastiter=i;
        break;
    end
end

loss=loss(1:lastiter+1);
timerun=timerun(1:lastiter+1);
stationarity=stationarity(1:lastiter+1);
orthrecord=orthrecord(1:lastiter+1);
var{1}=U;
var{2}=V';
end

function V=VFromVar(var)
V=double(var{2})';
end

function V=PolarRetraction(V)
[Q,~,P]=svd(double(V),'econ');
V=Q*P';
end

function loss=ObjectiveValue(U,V,ngmar,Lapk,alphat,lamda)
loss=0.5*norm(ngmar-U*V','fro')^2;
loss=loss+alphat/2*trace(V'*Lapk*V)+lamda*sum(U(:));
loss=real(loss);
end

function [stationarity,orthogonality]=StationarityValue(U,V,ngmar,Lapk,alphat,lamda,r)
gradU=U-ngmar*V;
Uprojection=max(U-1/r*gradU-lamda/r,0);
gradEuclidean=alphat*Lapk*V-ngmar'*U;
gradV=gradEuclidean-V*((V'*gradEuclidean+gradEuclidean'*V)/2);
stationarity=sqrt(norm(U-Uprojection,'fro')^2+norm(gradV,'fro')^2);
orthogonality=norm(V'*V-eye(size(V,2)),'fro');
end
