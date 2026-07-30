%% Original alternating solver for Semi-NMF
% var       : Initial matrices {U,V'}, where U is signed and V is nonnegative
% ngmar     : Data matrix whose columns are samples

function [var,loss,timerun]=SemiNMF(var,ngmar,maxiteropt,stopindex,~)

if(length(var)~=2)
    error('SemiNMF requires two initial matrices {U,V''}.');
end

ngmar=double(ngmar);
U=double(var{1});
H=max(double(var{2}),eps);
t1=tic;
loss=zeros(1,maxiteropt+1);
timerun=zeros(1,maxiteropt+1);
loss(1)=0.5*norm(ngmar-U*H,'fro')^2;
lastiter=maxiteropt;

for i=1:maxiteropt
    UK=U;
    HK=H;

    U=ngmar*H'*pinv(H*H');
    A=U'*ngmar;
    B=U'*U;
    numerator=PositivePart(A)+NegativePart(B)*H;
    denominator=NegativePart(A)+PositivePart(B)*H;
    H=H.*sqrt(max(numerator,0)./max(denominator,eps));
    H=max(H,eps);

    loss(i+1)=0.5*norm(ngmar-U*H,'fro')^2;
    timerun(i+1)=toc(t1);
    check1=norm(U-UK,'fro')^2+norm(H-HK,'fro')^2;
    check2=norm(UK,'fro')^2+norm(HK,'fro')^2;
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
var{2}=H;

end


function X=PositivePart(X)

X=(abs(X)+X)/2;

end


function X=NegativePart(X)

X=(abs(X)-X)/2;

end
