%% Proximal Alternating Hard-Thresholding and Retraction for GCOSNMF
% var         : Initial matrices, where var{1}=U and var{2}=V'
% ngmar       : Data matrix whose columns are samples
% aa          : Maximum number of non-zero elements of U
% maxiteropt  : Maximum number of iterations
% stopindex   : Indicator of the stop condition
% r           : Step factor, where r>1
% alphat      : Graph regularization parameter
% theta       : Adaptive step parameter, where 0<theta<1
% etamax      : Maximum adaptive step size
%
% The first three outputs follow the input and output form of the existing
% algorithms. stationarity and orthrecord are additionally returned for
% the convergence experiment.

function [var,loss,timerun,stationarity,orthrecord]=GCOSNMF(var,ngmar,aa,maxiteropt,stopindex,r,alphat,theta,etamax)

if(nargin<8)
    theta=0.5;
end

if(nargin<9)
    etamax=1;
end

if(length(var)~=2)
    error('GCOSNMF requires two initial matrices {U,V''}.');
end

if(r<=1)
    error('The step factor r must be greater than 1.');
end

if(alphat<0)
    error('The graph regularization parameter must be nonnegative.');
end

if(theta<=0 || theta>=1)
    error('The adaptive step parameter theta must satisfy 0<theta<1.');
end

if(etamax<=0)
    error('The maximum adaptive step size must be positive.');
end

ngmar=double(ngmar);
U=max(double(var{1}),0);
V=double(var{2})';

if(size(U,1)~=size(ngmar,1) || size(V,1)~=size(ngmar,2) || size(U,2)~=size(V,2))
    error('The dimensions of U, V and ngmar are incompatible.');
end

s=min(max(round(aa(1)),0),numel(U));
[U,~]=PROX(zeros(size(U)),U,s);
V=PolarRetraction(V);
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
loss(1)=ObjectiveValue(U,V,ngmar,Lapk,alphat);
[stationarity(1),orthrecord(1)]=StationarityValue(U,V,ngmar,Lapk,alphat,s);
lastiter=maxiteropt;

for i=1:maxiteropt
    UK=U;
    VK=V;

    %% Update the nonnegative cardinality-constrained basis matrix U
    gradU=U-ngmar*V;
    [U,~]=PROX(zeros(size(U)),U-1/r*gradU,s);

    %% Update the orthogonal sample representation V
    A=ngmar'*U;
    gradEuclidean=alphat*Lapk*V-A;
    gradV=gradEuclidean-V*((V'*gradEuclidean+gradEuclidean'*V)/2);
    stepbound=norm(gradEuclidean,'fro')+alphat*Lapbound;

    if(stepbound==0)
        stepsize=etamax;
    else
        stepsize=min(etamax,theta/stepbound);
    end

    V=PolarRetraction(V-stepsize*gradV);

    loss(i+1)=ObjectiveValue(U,V,ngmar,Lapk,alphat);
    [stationarity(i+1),orthrecord(i+1)]=StationarityValue(U,V,ngmar,Lapk,alphat,s);
    timerun(i+1)=toc(t1);


    check1=norm(U-UK,'fro')^2+norm(V-VK,'fro')^2;
    check2=norm(UK,'fro')^2+norm(VK,'fro')^2;
    Res=sqrt(check1)/max(sqrt(check2),eps);
    stop=stopcheck(Res,timerun(i+1),stopindex);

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


function V=PolarRetraction(V)

[Q,~,P]=svd(double(V),'econ');
V=Q*P';

end


function loss=ObjectiveValue(U,V,ngmar,Lapk,alphat)

loss=0.5*norm(ngmar-U*V','fro')^2;
loss=loss+alphat/2*trace(V'*Lapk*V);
loss=real(loss);

end


function [stationarity,orthogonality]=StationarityValue(U,V,ngmar,Lapk,alphat,s)

gradU=U-ngmar*V;
[Uprojection,~]=PROX(zeros(size(U)),U-gradU,s);
gradEuclidean=alphat*Lapk*V-ngmar'*U;
gradV=gradEuclidean-V*((V'*gradEuclidean+gradEuclidean'*V)/2);
stationarity=sqrt(norm(U-Uprojection,'fro')^2+norm(gradV,'fro')^2);
orthogonality=norm(V'*V-eye(size(V,2)),'fro');

end
