%% Original alternating solver for Semi-GNMFSCV
% var       : Initial matrices {U,V'}, where U is signed and V is nonnegative
% alpha     : Graph regularization parameter
% beta      : l1 sparsity parameter on the sample representation

function [var,loss,timerun]=SemiGNMFSCV(var,ngmar,maxiteropt,stopindex,alpha,beta)

if(length(var)~=2)
    error('SemiGNMFSCV requires two initial matrices {U,V''}.');
end

if(alpha<0 || beta<0)
    error('The graph and sparsity parameters must be nonnegative.');
end

ngmar=double(ngmar);
U=double(var{1});
V=max(double(var{2})',eps);
t1=tic;
[Lapk,W]=GraphLaplace(ngmar,5);
D=spdiags(sum(W,2),0,size(W,1),size(W,2));
loss=zeros(1,maxiteropt+1);
timerun=zeros(1,maxiteropt+1);
loss(1)=ObjectiveValue(U,V,ngmar,Lapk,alpha,beta);
lastiter=maxiteropt;

for i=1:maxiteropt
    UK=U;
    VK=V;

    U=ngmar*V*pinv(V'*V);
    A=ngmar'*U;
    B=U'*U;
    numerator=2*PositivePart(A)+2*V*NegativePart(B)+2*alpha*W*V;
    denominator=2*NegativePart(A)+2*V*PositivePart(B)+2*alpha*D*V+beta;
    V=V.*sqrt(max(numerator,0)./max(denominator,eps));
    V=max(V,eps);

    loss(i+1)=ObjectiveValue(U,V,ngmar,Lapk,alpha,beta);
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
var{1}=U;
var{2}=V';

end


function value=ObjectiveValue(U,V,ngmar,Lapk,alpha,beta)

value=norm(ngmar-U*V','fro')^2;
value=value+alpha*trace(V'*Lapk*V)+beta*sum(V(:));
value=real(value);

end


function X=PositivePart(X)

X=(abs(X)+X)/2;

end


function X=NegativePart(X)

X=(abs(X)-X)/2;

end
